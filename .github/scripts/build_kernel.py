#!/usr/bin/env python3
"""Assemble a self-contained Kaggle kernel directory for one AVDub stage.

Called by pipeline_orchestrator.yml. It copies the shared ``core`` package and
the selected stage script, merges dependency manifests, injects credentials as
environment variables in ``runtime.env`` (values come only from env vars set by
GitHub Actions), writes a slug-matched notebook and rewrites kernel-metadata.json
with the stage's Kaggle username.

No token is ever printed to the build log.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List

STAGES: Dict[int, tuple[str, str, str]] = {
    1: ("01_perception", "run_perception.py", "avdub-stage1-perception"),
    2: ("02_translation", "run_translation.py", "avdub-stage2-translation"),
    3: ("03_synthesis", "run_synthesis.py", "avdub-stage3-synthesis"),
}

SHARED_ENV_KEYS: List[str] = [
    "GH_PAT_TOKEN",
    "GITHUB_REPOSITORY_OWNER",
    "GITHUB_REPOSITORY",
    "STATE_BRANCH",
    "STATE_PATH",
    "RELEASE_TAG_PREFIX",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
    "HF_TOKEN",
    "SOURCE_VIDEO_ASSET",
    "GPU_IDS",
    "WHISPER_MODEL",
    "DEMUCS_MODEL",
    "WAV2VEC_MODEL",
    "OCR_LANG",
    "VLM_MODEL",
    "TTS_MODEL",
    "MAX_CHARS_PER_LINE",
    "CHARS_PER_SECOND",
    "ATEMPO_MIN",
    "ATEMPO_MAX",
    "BGM_VOLUME",
    "FFMPEG_THREADS",
    "TTS_SAMPLE_RATE",
    "OCR_INTERVAL_SEC",
    "VLM_INTERVAL_SEC",
    "MAX_VISUAL_FRAMES",
    "STAGE1_TIMEOUT_SEC",
    "STAGE2_TIMEOUT_SEC",
    "STAGE3_TTS_TIMEOUT_SEC",
    "MUX_TIMEOUT_SEC",
    "LOG_LEVEL",
]

STAGE_ENV_KEYS: Dict[int, List[str]] = {
    1: ["PERCEPTION_KAGGLE_USER", "PERCEPTION_KAGGLE_KEY"],
    2: ["TRANSLATION_KAGGLE_USER", "TRANSLATION_KAGGLE_KEY"],
    3: ["SYNTHESIS_KAGGLE_USER", "SYNTHESIS_KAGGLE_KEY"],
}


def make_notebook(script_name: str, stage: int) -> dict:
    return {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# AVDub - Stage {stage}\n",
                    "Assembled automatically by `.github/scripts/build_kernel.py`. "
                    "Do not edit inside Kaggle.",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os, sys, subprocess\n",
                    "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'])\n",
                    "from dotenv import load_dotenv\n",
                    "load_dotenv('runtime.env', override=True)\n",
                    "sys.path.insert(0, os.getcwd())",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import torch\n",
                    "n = torch.cuda.device_count()\n",
                    "assert n >= 2, f'This pipeline requires 2 GPUs, found {n}'\n",
                    "print('GPUs:', [torch.cuda.get_device_name(i) for i in range(n)])",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import runpy\n",
                    f"runpy.run_path('{script_name}', run_name='__main__')",
                ],
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--repo-root", default=None)
    args = parser.parse_args()

    root = Path(args.repo_root or Path(__file__).resolve().parents[2]).resolve()
    folder, script, slug = STAGES[args.stage]
    out = Path(args.output_dir).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    shutil.copytree(
        root / "core",
        out / "core",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )
    shutil.copy2(root / folder / script, out / script)
    requirements = (
        (root / "core" / "requirements.txt").read_text(encoding="utf-8").strip()
        + "\n"
        + (root / folder / "requirements.txt").read_text(encoding="utf-8").strip()
        + "\n"
    )
    (out / "requirements.txt").write_text(requirements, encoding="utf-8")

    kaggle_user = os.environ.get("KAGGLE_USER") or os.environ.get("KAGGLE_USERNAME")
    if not kaggle_user:
        raise SystemExit("KAGGLE_USER is required to build kernel-metadata.json")
    metadata = json.loads((root / folder / "kernel-metadata.json").read_text(encoding="utf-8"))
    metadata["id"] = f"{kaggle_user}/{slug}"
    # kaggle-cli v2 requires ``code_file`` pointing at the notebook and validates
    # that slugify(title) == slug. Keep the title equal to the slug to satisfy it.
    metadata["code_file"] = f"{slug}.ipynb"
    metadata["title"] = slug
    (out / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    runtime_env: Dict[str, str] = {}
    for key in SHARED_ENV_KEYS + STAGE_ENV_KEYS[args.stage]:
        if key in os.environ:
            runtime_env[key] = os.environ[key]
    runtime_env["JOB_ID"] = args.job_id
    runtime_env.setdefault("WORK_DIR", "/tmp/avdub")
    runtime_env.setdefault("STATE_BRANCH", "pipeline-state")
    if "GITHUB_REPOSITORY" not in runtime_env and runtime_env.get("GITHUB_REPOSITORY_OWNER"):
        runtime_env["GITHUB_REPOSITORY"] = f"{runtime_env['GITHUB_REPOSITORY_OWNER']}/repo"
    (out / "runtime.env").write_text(
        "".join(f"{k}={json.dumps(v)}\n" for k, v in runtime_env.items()), encoding="utf-8"
    )

    (out / f"{slug}.ipynb").write_text(
        json.dumps(make_notebook(script, args.stage), indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Built kernel: {metadata['id']}")
    print(f"  files: {script}, core/, requirements.txt, runtime.env, {slug}.ipynb")
    print(f"  runtime keys injected: {len(runtime_env)} (values redacted)")


if __name__ == "__main__":
    main()
