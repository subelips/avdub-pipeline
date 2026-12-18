"""GitHub-native storage layer for the decoupled dubbing pipeline.

* JSON state & phase scripts live on the ``pipeline-state`` branch and are
  written through the Contents API with optimistic-concurrency retry (409/422).
* Binary artifacts live in a Release tagged ``<release_tag_prefix><job_id>``
  and are transferred through the Releases API with streaming progress bars.
* Phase completion is signalled with a ``repository_dispatch`` event.

Only the token from ``GH_PAT_TOKEN`` is used; no secret is stored in the repo.
"""
from __future__ import annotations

import base64
import copy
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import requests

from .config import Settings
from .utils import logger, utcnow_iso

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - fallback for minimal environments
    class tqdm:  # type: ignore[no-redef]
        def __init__(self, total=None, unit="B", unit_scale=False, desc=""):
            self.total, self.n, self.desc = total, 0, desc

        def update(self, n):
            self.n += n

        def refresh(self):
            pass

        def close(self):
            pass


class GitHubAPIError(RuntimeError):
    def __init__(self, status: int, message: str, method: str = "", url: str = "") -> None:
        super().__init__(f"GitHub API {status} on {method} {url}: {message}")
        self.status = status
        self.message = message


class _ProgressReader:
    """File-like reader that advances a tqdm bar as requests pulls bytes."""

    def __init__(self, handle, bar) -> None:
        self.handle = handle
        self.bar = bar

    def read(self, size: int = -1) -> bytes:
        chunk = self.handle.read(size)
        if chunk:
            self.bar.update(len(chunk))
        return chunk

    def __len__(self) -> int:
        return int(self.bar.total or 0)

    def seekable(self) -> bool:
        return True

    def seek(self, *args, **kwargs):
        return self.handle.seek(*args, **kwargs)

    def reset(self) -> None:
        self.handle.seek(0)
        self.bar.n = 0
        self.bar.refresh()


class GitHubClient:
    def __init__(self, settings: Settings, session: Optional[requests.Session] = None) -> None:
        self.settings = settings
        self.session = session or requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {settings.github_token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "pipeline-pipeline/1.0",
            }
        )

    # ------------------------------------------------------------------ #
    # Low level transport
    # ------------------------------------------------------------------ #
    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[dict] = None,
        json_body: Optional[dict] = None,
        data: Any = None,
        headers: Optional[dict] = None,
        allowed: tuple[int, ...] = (200, 201, 202, 204),
        attempts: Optional[int] = None,
        timeout: Optional[int] = None,
        stream: bool = False,
    ) -> Any:
        url = path if path.startswith("http") else f"{self.settings.api_root}{path}"
        tries = attempts or self.settings.max_retries
        last: Optional[BaseException] = None

        for attempt in range(1, tries + 1):
            try:
                resp = self.session.request(
                    method,
                    url,
                    params=params,
                    json=json_body,
                    data=data,
                    headers=headers,
                    timeout=timeout or self.settings.api_timeout,
                    stream=stream,
                )
            except requests.RequestException as exc:
                last = exc
            else:
                status = resp.status_code
                if status in allowed:
                    if status == 204 or not resp.content:
                        return None
                    return resp.json() if resp.headers.get("Content-Type", "").startswith("application/json") else resp.content

                # Secondary rate limits and transport-level server errors are retryable.
                retry_after = resp.headers.get("Retry-After")
                rate_limited = status in (403, 429) and (
                    resp.headers.get("X-RateLimit-Remaining") == "0" or retry_after
                )
                if (rate_limited or 500 <= status < 600) and attempt < tries:
                    delay = int(retry_after or 0) if retry_after else min(60, 2 ** attempt)
                    logger.warning(
                        "%s %s -> %s, retrying in %ds (%d/%d)", method, url, status, delay, attempt, tries
                    )
                    time.sleep(delay)
                    continue
                last = GitHubAPIError(status, resp.text[:400], method, url)
                if status == 404:
                    break
                if attempt < tries and status in (409, 422):
                    time.sleep(min(30, 2 ** attempt))
                    continue
            if attempt < tries:
                time.sleep(min(30, 2 ** attempt))

        assert last is not None
        raise last if isinstance(last, BaseException) else RuntimeError(str(last))

    # ------------------------------------------------------------------ #
    # Contents API - state branch
    # ------------------------------------------------------------------ #
    def get_file(self, path: str, branch: Optional[str] = None) -> Optional[Dict[str, Any]]:
        try:
            meta = self._request(
                "GET",
                f"/contents/{quote(path, safe='/')}",
                params={"ref": branch or self.settings.state_branch},
            )
        except GitHubAPIError as exc:
            if exc.status == 404:
                return None
            raise
        raw = (meta.get("content") or "").replace("\n", "")
        try:
            content: Any = base64.b64decode(raw).decode("utf-8")
        except (UnicodeDecodeError, ValueError):
            content = base64.b64decode(raw)
        return {"sha": meta["sha"], "data": content, "meta": meta, "path": path}

    def read_json(self, path: str, branch: Optional[str] = None, default: Any = None) -> Any:
        obj = self.get_file(path, branch)
        if obj is None:
            return default
        data = obj["data"]
        return json.loads(data) if isinstance(data, str) else data

    def _put_blob(
        self,
        path: str,
        content: bytes,
        message: str,
        branch: Optional[str],
        sha: Optional[str],
    ) -> dict:
        body: Dict[str, Any] = {
            "message": message,
            "content": base64.b64encode(content).decode("ascii"),
            "branch": branch or self.settings.state_branch,
        }
        if sha:
            body["sha"] = sha
        return self._request("PUT", f"/contents/{quote(path, safe='/')}", json_body=body)

    def write_bytes(
        self,
        path: str,
        content: bytes,
        message: str,
        branch: Optional[str] = None,
        attempts: Optional[int] = None,
    ) -> dict:
        """Read-modify-write with SHA refresh so concurrent phases cannot clobber each other."""
        tries = attempts or self.settings.max_retries
        for attempt in range(1, tries + 1):
            current = self.get_file(path, branch)
            sha = current["sha"] if current else None
            try:
                return self._put_blob(path, content, message, branch, sha)
            except GitHubAPIError as exc:
                if exc.status in (409, 422) and attempt < tries:
                    logger.warning("Commit conflict on %s, refreshing SHA (%d/%d)", path, attempt, tries)
                    time.sleep(min(20, 1.5 * attempt))
                    continue
                raise
        raise RuntimeError("unreachable")

    def write_json(self, path: str, data: Any, message: str, branch: Optional[str] = None) -> dict:
        text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        return self.write_bytes(path, text.encode("utf-8"), message, branch)

    # ------------------------------------------------------------------ #
    # Job state helpers
    # ------------------------------------------------------------------ #
    def get_job(self, job_id: str, branch: Optional[str] = None) -> Dict[str, Any]:
        doc = self.read_json(self.settings.state_path, branch, default={}) or {}
        job = (doc.get("jobs") or {}).get(job_id)
        if job is None:
            raise KeyError(f"Job '{job_id}' not found on branch {branch or self.settings.state_branch}")
        return job

    def update_job(
        self,
        job_id: str,
        patch: Dict[str, Any],
        *,
        phase: int,
        status: str,
        message: str,
        branch: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Atomically merge a patch into jobs.json and append one history entry.

        The entire read-modify-write cycle is retried when another phase commits
        first, so two kernels finishing simultaneously cannot lose an update.
        """
        patch = copy.deepcopy(patch)
        now = utcnow_iso()
        for attempt in range(1, self.settings.max_retries + 1):
            current = self.get_file(self.settings.state_path, branch)
            doc = json.loads(current["data"]) if current else {"version": 1, "jobs": {}}
            jobs = doc.setdefault("jobs", {})
            job = jobs.setdefault(job_id, {"job_id": job_id, "created_at": now})

            for key, value in patch.items():
                if isinstance(value, dict) and isinstance(job.get(key), dict):
                    job[key].update(value)
                else:
                    job[key] = value

            job["job_id"] = job_id
            job["status"] = status
            job["updated_at"] = now
            job.setdefault("artifacts", {})
            job.setdefault("scripts", {})
            job.setdefault("history", []).append(
                {"phase": phase, "status": status, "at": now, "message": message}
            )
            doc["updated_at"] = now

            try:
                self._put_blob(
                    self.settings.state_path,
                    (json.dumps(doc, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
                    f"[pipeline] {job_id}: {status}",
                    branch,
                    current["sha"] if current else None,
                )
                logger.info("Job %s -> %s", job_id, status)
                return job
            except GitHubAPIError as exc:
                if exc.status in (409, 422) and attempt < self.settings.max_retries:
                    logger.warning("jobs.json conflict, re-reading (%d/%d)", attempt, self.settings.max_retries)
                    time.sleep(min(20, 1.5 * attempt))
                    continue
                raise
        raise RuntimeError("unreachable")

    def link_script(self, job_id: str, key: str, path: str, *, phase: int, status: str) -> Dict[str, Any]:
        return self.update_job(
            job_id,
            {"scripts": {key: path}},
            phase=phase,
            status=status,
            message=f"{key} written to {path}",
        )

    # ------------------------------------------------------------------ #
    # Releases API - binary artifacts
    # ------------------------------------------------------------------ #
    def get_release(self, tag: str) -> Optional[dict]:
        try:
            return self._request("GET", f"/releases/tags/{quote(tag, safe='')}")
        except GitHubAPIError as exc:
            if exc.status == 404:
                return None
            raise

    def ensure_release(self, tag: str, body: str = "") -> dict:
        release = self.get_release(tag)
        if release:
            return release
        try:
            return self._request(
                "POST",
                "/releases",
                json_body={
                    "tag_name": tag,
                    "name": tag,
                    "body": body or f"AVDub artifacts for {tag}",
                    "draft": False,
                    "prerelease": False,
                },
            )
        except GitHubAPIError as exc:
            if exc.status == 422:  # another worker created it between GET and POST
                existing = self.get_release(tag)
                if existing:
                    return existing
            raise

    def list_assets(self, release: dict) -> List[dict]:
        assets = list(release.get("assets") or [])
        if len(assets) >= 100:
            page = 2
            while True:
                extra = self._request(
                    "GET",
                    f"/releases/{release['id']}/assets",
                    params={"per_page": 100, "page": page},
                )
                if not extra:
                    break
                assets.extend(extra)
                page += 1
        return assets

    def find_asset(self, tag: str, name: str) -> Optional[dict]:
        release = self.get_release(tag)
        if not release:
            return None
        return next((a for a in self.list_assets(release) if a["name"] == name), None)

    def upload_asset(
        self,
        tag: str,
        file_path: str | Path,
        *,
        name: Optional[str] = None,
        label: Optional[str] = None,
        overwrite: bool = True,
        content_type: str = "application/octet-stream",
    ) -> dict:
        src = Path(file_path)
        if not src.is_file():
            raise FileNotFoundError(src)
        asset_name = name or src.name
        release = self.ensure_release(tag)

        if overwrite:
            for asset in self.list_assets(release):
                if asset["name"] == asset_name:
                    logger.info("Deleting stale release asset %s before re-upload", asset_name)
                    self._request("DELETE", f"/releases/assets/{asset['id']}", allowed=(204,))

        upload_url = release["upload_url"].split("{", 1)[0]
        total = src.stat().st_size
        bar = tqdm(total=total, unit="B", unit_scale=True, desc=f"upload {asset_name}")
        params = {"name": asset_name, "label": label or asset_name}
        headers = {"Content-Type": content_type}

        for attempt in range(1, self.settings.max_retries + 1):
            with src.open("rb") as handle:
                reader = _ProgressReader(handle, bar)
                try:
                    asset = self._request(
                        "POST",
                        upload_url,
                        params=params,
                        data=reader,
                        headers=headers,
                        allowed=(201,),
                        attempts=1,
                        timeout=max(300, self.settings.api_timeout),
                    )
                    bar.close()
                    logger.info("Uploaded %s (%d bytes) -> %s", asset_name, total, tag)
                    return asset
                except (GitHubAPIError, requests.RequestException) as exc:
                    if attempt == self.settings.max_retries:
                        bar.close()
                        raise
                    logger.warning("Upload of %s failed (%s), retry %d", asset_name, exc, attempt)
                    time.sleep(min(30, 2 ** attempt))
                    bar.n = 0
                    bar.refresh()
        raise RuntimeError("unreachable")

    def download_asset(self, tag: str, name: str, dest_path: str | Path) -> Path:
        asset = self.find_asset(tag, name)
        if asset is None:
            raise FileNotFoundError(f"Asset '{name}' not found in release '{tag}'")
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        total = int(asset.get("size") or 0)

        for attempt in range(1, self.settings.max_retries + 1):
            bar = tqdm(total=total or None, unit="B", unit_scale=True, desc=f"download {name}")
            try:
                resp = self.session.get(
                    asset["url"],
                    headers={"Accept": "application/octet-stream"},
                    stream=True,
                    timeout=(30, 300),
                )
                if resp.status_code != 200:
                    raise GitHubAPIError(resp.status_code, resp.text[:300], "GET", asset["url"])
                with tmp.open("wb") as out:
                    for chunk in resp.iter_content(chunk_size=1 << 20):
                        if chunk:
                            out.write(chunk)
                            bar.update(len(chunk))
                bar.close()
                tmp.replace(dest)
                logger.info("Downloaded %s -> %s (%d bytes)", name, dest, dest.stat().st_size)
                return dest
            except (GitHubAPIError, requests.RequestException) as exc:
                bar.close()
                tmp.unlink(missing_ok=True)
                if attempt == self.settings.max_retries:
                    raise
                logger.warning("Download of %s failed (%s), retry %d", name, exc, attempt)
                time.sleep(min(30, 2 ** attempt))
        raise RuntimeError("unreachable")

    def asset_url(self, tag: str, name: str) -> str:
        asset = self.find_asset(tag, name)
        if asset is None:
            raise FileNotFoundError(f"Asset '{name}' not found in release '{tag}'")
        return asset["browser_download_url"]

    # ------------------------------------------------------------------ #
    # Dispatch
    # ------------------------------------------------------------------ #
    def send_dispatch(self, event_type: str, client_payload: Optional[dict] = None) -> None:
        """Trigger the next phase through GitHub Actions `repository_dispatch`."""
        payload = {
            "event_type": event_type,
            "client_payload": client_payload or {},
        }
        self._request("POST", "/dispatches", json_body=payload, allowed=(204,))
        logger.info("repository_dispatch '%s' sent with payload %s", event_type, client_payload)
