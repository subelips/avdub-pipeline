"""Local, filesystem-backed replacement for the GitHub handoff between stages.

Used by the single-notebook unified pipeline. It implements the exact subset of
``GitHubClient`` / ``TelegramNotifier`` methods that the three stage ``run()``
functions call, so those functions can execute unmodified in one kernel. State
JSON and release assets are kept under a single local work directory; binary
assets are seeded once at the start (from the real release) and the finished
artifacts are uploaded once at the end by the unified driver.

No credentials or network access are used by this class.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .utils import logger, utcnow_iso


class LocalHandoff:
    """Duck-typed stand-in for GitHubClient backed by local files."""

    def __init__(self, job: Dict[str, Any], work: Path, seed_assets: Optional[Path] = None) -> None:
        self.job = copy.deepcopy(job)
        self.root = Path(work).resolve()
        self.assets_dir = self.root / "assets"
        self.state_dir = self.root / "state"
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        if seed_assets:
            seed = Path(seed_assets)
            if seed.is_dir():
                for src in seed.iterdir():
                    if src.is_file():
                        (self.assets_dir / src.name).write_bytes(src.read_bytes())

    # -- state ---------------------------------------------------------- #
    def _state_path(self, path: str) -> Path:
        return self.state_dir / path

    def read_json(self, path: str, branch: Optional[str] = None, default: Any = None) -> Any:
        target = self._state_path(path)
        if not target.is_file():
            return default
        try:
            return json.loads(target.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return default

    def write_json(self, path: str, data: Any, message: str, branch: Optional[str] = None) -> dict:
        target = self._state_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        logger.info("[handoff] state <- %s (%s)", path, message)
        return {"path": str(target)}

    def get_job(self, job_id: str, branch: Optional[str] = None) -> Dict[str, Any]:
        return copy.deepcopy(self.job)

    def update_job(self, job_id: str, patch: Dict[str, Any], *, phase: int, status: str,
                   message: str, branch: Optional[str] = None) -> Dict[str, Any]:
        now = utcnow_iso()
        for key, value in patch.items():
            if isinstance(value, dict) and isinstance(self.job.get(key), dict):
                self.job[key].update(value)
            else:
                self.job[key] = value
        self.job["job_id"] = job_id
        self.job["status"] = status
        self.job["updated_at"] = now
        self.job.setdefault("artifacts", {})
        self.job.setdefault("scripts", {})
        self.job.setdefault("history", []).append(
            {"phase": phase, "status": status, "at": now, "message": message})
        logger.info("[handoff] job %s -> %s", job_id, status)
        return copy.deepcopy(self.job)

    # -- release assets -------------------------------------------------- #
    def ensure_release(self, tag: str, body: str = "") -> dict:
        return {"tag_name": tag, "id": 1, "upload_url": "local"}

    def list_assets(self, release: dict) -> List[dict]:
        return [{"name": p.name, "size": p.stat().st_size}
                for p in sorted(self.assets_dir.iterdir()) if p.is_file()]

    def find_asset(self, tag: str, name: str) -> Optional[dict]:
        target = self.assets_dir / name
        if target.is_file():
            return {"name": name, "size": target.stat().st_size,
                    "browser_download_url": f"local://{name}"}
        return None

    def download_asset(self, tag: str, name: str, dest_path: str | Path) -> Path:
        src = self.assets_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"Local handoff asset '{name}' not seeded")
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(src.read_bytes())
        logger.info("[handoff] asset <- %s", name)
        return dest

    def upload_asset(self, tag: str, file_path: str | Path, *, name: Optional[str] = None,
                     label: Optional[str] = None, overwrite: bool = True,
                     content_type: str = "application/octet-stream") -> dict:
        src = Path(file_path)
        if not src.is_file():
            raise FileNotFoundError(src)
        asset_name = name or src.name
        dest = self.assets_dir / asset_name
        dest.write_bytes(src.read_bytes())
        logger.info("[handoff] asset -> %s", asset_name)
        return {"name": asset_name, "size": dest.stat().st_size,
                "browser_download_url": f"local://{asset_name}"}

    # -- dispatch -------------------------------------------------------- #
    def send_dispatch(self, event_type: str, client_payload: Optional[dict] = None) -> None:
        # In a single process there is no next kernel to dispatch; record it only.
        logger.info("[handoff] dispatch suppressed: %s", event_type)


class NoopTelegram:
    """Silent stand-in so a local run sends no external notifications."""

    @classmethod
    def from_settings(cls, settings: Any) -> "NoopTelegram":
        return cls()

    def phase_started(self, phase: int, job_id: str, detail: str = "") -> bool:
        logger.info("[unified] phase %d started: %s", phase, detail)
        return True

    def phase_completed(self, phase: int, job_id: str, detail: str = "") -> bool:
        logger.info("[unified] phase %d complete: %s", phase, detail)
        return True

    def phase_failed(self, phase: int, job_id: str, exc: BaseException, context: str = "") -> bool:
        logger.error("[unified] phase %d failed: %s", phase, exc)
        return True

    def final_link(self, job_id: str, download_url: str, size_mb: Optional[float] = None) -> bool:
        logger.info("[unified] final: %s (%.1f MB)", download_url, size_mb or 0)
        return True
