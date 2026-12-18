#!/usr/bin/env python3
"""Notebook entry point for the unified single-kernel AVDub pipeline."""
import os

from core.config import Settings
from core.unified_pipeline import run_unified


def main() -> None:
    settings = Settings.from_env(phase=3)  # validation gates expect a final-phase context
    job_id = os.environ.get("JOB_ID")
    if not job_id:
        raise RuntimeError("JOB_ID is required")
    result = run_unified(job_id, settings)
    print("[unified] RESULT " + __import__("json").dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
