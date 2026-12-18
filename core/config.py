"""Shared configuration for the Automated Video Localization & Dubbing Pipeline.

Every credential is read from the environment (a ``.env`` file locally, Repository
Secrets / injected kernel runtime env on CI).  Nothing sensitive is hard-coded here.

Naming: the workflow steps are called *phases* (perception / translation /
synthesis). An integer ``phase`` (0/1/2/3) is kept internally only for
ordering comparisons; no sequence number ever appears in a user-visible name.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

try:  # python-dotenv is optional outside the kernels
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    def load_dotenv(*_args, **_kwargs):  # type: ignore
        return False


# --------------------------------------------------------------------------- #
# Event / status vocabulary shared by all phases and the orchestrator
# --------------------------------------------------------------------------- #
PHASE_NAMES: Dict[int, str] = {
    1: "perception",
    2: "translation",
    3: "synthesis",
}

PHASE_LABELS: Dict[int, str] = {
    1: "Multimodal Perception & Audio Separation",
    2: "Context-Aware Diarization & Localization",
    3: "Neural Voice Cloning & Video Muxing",
}

# repository_dispatch event_type emitted by each phase on success
DONE_EVENTS: Dict[int, str] = {
    1: "perception_done",
    2: "translation_done",
    3: "synthesis_done",
}

# repository_dispatch event_type emitted on unrecoverable failure
FAILURE_EVENT = "pipeline_failed"

# Job status values written to state/jobs.json
STATUS_QUEUED = "QUEUED"
STATUS_PERCEPTION_RUNNING = "PERCEPTION_RUNNING"
STATUS_PERCEPTION_COMPLETED = "PERCEPTION_COMPLETED"
STATUS_TRANSLATION_RUNNING = "TRANSLATION_RUNNING"
STATUS_TRANSLATION_COMPLETED = "TRANSLATION_COMPLETED"
STATUS_SYNTHESIS_RUNNING = "SYNTHESIS_RUNNING"
STATUS_COMPLETED = "COMPLETED"
STATUS_FAILED = "FAILED"

DEFAULT_GPUS = (0, 1)


def _env(name: str, default: Optional[str] = None, required: bool = False) -> Optional[str]:
    value = os.environ.get(name, default)
    if required and (value is None or str(value).strip() == ""):
        raise RuntimeError(
            f"Missing required environment variable '{name}'. "
            "Set it in .env for local runs or as a GitHub Repository Secret / "
            "injected kernel runtime env on CI."
        )
    return value


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)) or default)
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)) or default)
    except (TypeError, ValueError):
        return default


@dataclass
class Settings:
    """Immutable-by-convention runtime settings, populated from the environment."""

    github_token: str
    repo_owner: str
    repo_name: str
    state_branch: str = "pipeline-state"
    state_path: str = "state/jobs.json"
    release_tag_prefix: str = "job-"
    job_id: Optional[str] = None
    source_video_asset: str = "source.mp4"
    work_dir: Path = field(default_factory=lambda: Path(os.environ.get("WORK_DIR", "/tmp/pipeline")))

    telegram_bot_token: Optional[str] = None
    telegram_chat_id: Optional[str] = None

    # Model identifiers (override freely; defaults follow the documented design)
    whisper_model: str = "large-v3"
    demucs_model: str = "htdemucs"
    wav2vec_model: str = "facebook/wav2vec2-base-960h"
    ocr_lang: str = "ch_sim"
    vlm_model: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    tts_model: str = "pnnbao-ump/VieNeu-TTS-v3-Turbo"

    # Localization / synthesis constraints
    max_chars_per_line: int = 220
    chars_per_second: float = 11.0
    atempo_min: float = 0.85
    atempo_max: float = 1.25
    bgm_volume: float = 0.45
    api_timeout: int = 60
    max_retries: int = 5

    gpus: tuple = DEFAULT_GPUS
    phase: Optional[int] = None

    # ------------------------------------------------------------------ #
    @classmethod
    def from_env(cls, phase: Optional[int] = None, dotenv_path: Optional[str] = None) -> "Settings":
        """Build settings, optionally loading a local ``.env`` first."""
        load_dotenv(dotenv_path or os.environ.get("AVDUB_DOTENV", ".env"), override=False)
        return cls(
            github_token=str(_env("GH_PAT_TOKEN", required=True)),
            repo_owner=str(_env("GITHUB_REPOSITORY_OWNER", required=True)),
            repo_name=str(
                _env("GITHUB_REPOSITORY", f"{_env('GITHUB_REPOSITORY_OWNER', '')}/repo")
                .split("/", 1)[-1]
            ),
            state_branch=str(_env("STATE_BRANCH", "pipeline-state")),
            state_path=str(_env("STATE_PATH", "state/jobs.json")),
            release_tag_prefix=str(_env("RELEASE_TAG_PREFIX", "job-")),
            job_id=os.environ.get("JOB_ID"),
            source_video_asset=str(os.environ.get("SOURCE_VIDEO_ASSET", "source.mp4")),
            work_dir=Path(os.environ.get("WORK_DIR", "/tmp/pipeline")),
            telegram_bot_token=os.environ.get("TELEGRAM_BOT_TOKEN"),
            telegram_chat_id=os.environ.get("TELEGRAM_CHAT_ID"),
            whisper_model=str(_env("WHISPER_MODEL", "large-v3")),
            demucs_model=str(_env("DEMUCS_MODEL", "htdemucs")),
            wav2vec_model=str(_env("WAV2VEC_MODEL", "facebook/wav2vec2-base-960h")),
            ocr_lang=str(_env("OCR_LANG", "ch_sim")),
            vlm_model=str(_env("VLM_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")),
            tts_model=str(_env("TTS_MODEL", "pnnbao-ump/VieNeu-TTS-v3-Turbo")),
            max_chars_per_line=_env_int("MAX_CHARS_PER_LINE", 220),
            chars_per_second=_env_float("CHARS_PER_SECOND", 11.0),
            atempo_min=_env_float("ATEMPO_MIN", 0.85),
            atempo_max=_env_float("ATEMPO_MAX", 1.25),
            bgm_volume=_env_float("BGM_VOLUME", 0.45),
            api_timeout=_env_int("GITHUB_API_TIMEOUT", 60),
            max_retries=_env_int("GITHUB_MAX_RETRIES", 5),
            gpus=tuple(int(g) for g in str(_env("GPU_IDS", "0,1")).split(",") if g.strip()),
            phase=phase,
        )

    # ------------------------------------------------------------------ #
    @property
    def repo_slug(self) -> str:
        return f"{self.repo_owner}/{self.repo_name}"

    @property
    def api_root(self) -> str:
        return f"https://api.github.com/repos/{self.repo_slug}"

    def release_tag(self, job_id: Optional[str] = None) -> str:
        jid = job_id or self.job_id
        if not jid:
            raise ValueError("job_id is not set (pass --job-id or set JOB_ID)")
        return f"{self.release_tag_prefix}{jid}"

    def state_script_path(self, job_id: Optional[str] = None, filename: str = "perception_raw.json") -> str:
        jid = job_id or self.job_id
        if not jid:
            raise ValueError("job_id is not set")
        return f"state/jobs/{jid}/{filename}"

    def require_job_id(self) -> str:
        if not self.job_id:
            raise ValueError("JOB_ID environment variable is required")
        return self.job_id

    def require_phase_credentials(self) -> tuple[str, str]:
        """Return the (user, key) pair for the *active* phase only.

        Keeps the three credential sets isolated so that the translation kernel
        can never accidentally use perception credentials, even if all six vars
        are present.
        """
        mapping = {
            1: ("PERCEPTION_KAGGLE_USER", "PERCEPTION_KAGGLE_KEY"),
            2: ("TRANSLATION_KAGGLE_USER", "TRANSLATION_KAGGLE_KEY"),
            3: ("SYNTHESIS_KAGGLE_USER", "SYNTHESIS_KAGGLE_KEY"),
        }
        if self.phase not in mapping:
            raise ValueError("settings.phase must be 1, 2 or 3 to read phase credentials")
        u_var, k_var = mapping[self.phase]
        return (
            str(_env(u_var, required=True)),
            str(_env(k_var, required=True)),
        )
