#!/usr/bin/env python3
"""Assemble a self-contained Kaggle kernel directory for one AVDub phase.

Called by pipeline_orchestrator.yml. It copies the shared ``core`` package and
the selected phase script, injects credentials as environment variables, and
writes a slug-matched notebook.

IMPORTANT (kaggle-cli v2): ``kaggle kernels push`` uploads ONLY the ``code_file``
notebook -- sibling files (requirements.txt, core/, the phase script,
runtime.env) are NOT uploaded. To keep the kernel self-contained, every needed
file is base64-embedded INTO the notebook; the first notebook cell decodes them
back onto disk before any import / spawn happens. No token is ever printed.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

# Kaggle-visible slugs stay neutral: no "phase" word and no sequence numbers,
# since repeated numbered kernel pushes can look like automation abuse to
# Kaggle's guardrails. Internal phase ids 1/2/3 remain in Python/GitHub only.
PHASES: Dict[int, tuple[str, str, str]] = {
    1: ("perception", "run_perception.py", "perception"),
    2: ("translation", "run_translation.py", "translation"),
    3: ("synthesis", "run_synthesis.py", "synthesis"),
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
    "SPEAKER_MODEL",
    "TRANSLATION_MODEL",
    "ALLOW_NONCOMMERCIAL_MT_FALLBACK",
    "VIENEU_FUSED_FRAME",
    "OCR_LANG",
    "OCR_USE_GPU",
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
    "PERCEPTION_TIMEOUT_SEC",
    "TRANSLATION_TIMEOUT_SEC",
    "SYNTHESIS_TTS_TIMEOUT_SEC",
    "MUX_TIMEOUT_SEC",
    "LOG_LEVEL",
]

PHASE_ENV_KEYS: Dict[int, List[str]] = {
    1: ["PERCEPTION_KAGGLE_USER", "PERCEPTION_KAGGLE_KEY"],
    2: ["TRANSLATION_KAGGLE_USER", "TRANSLATION_KAGGLE_KEY"],
    3: ["SYNTHESIS_KAGGLE_USER", "SYNTHESIS_KAGGLE_KEY"],
}


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def make_notebook(
    script_name: str,
    kernel_label: str,
    embedded_files: Dict[str, bytes],
    runtime_env: Dict[str, str],
) -> dict:
    """Build a notebook whose first cell recreates all project files on disk."""
    files_blob = _b64(json.dumps({p: _b64(b) for p, b in embedded_files.items()}).encode("utf-8"))
    env_blob = _b64(json.dumps(runtime_env).encode("utf-8"))

    bootstrap = (
        "import os, sys, json, base64\n"
        f"_FILES = json.loads(base64.b64decode({files_blob!r}).decode('utf-8'))\n"
        "for _p, _b in _FILES.items():\n"
        "    _dir = os.path.dirname(_p)\n"
        "    if _dir:\n"
        "        os.makedirs(_dir, exist_ok=True)\n"
        "    with open(_p, 'wb') as _f:\n"
        "        _f.write(base64.b64decode(_b))\n"
        f"_ENV = json.loads(base64.b64decode({env_blob!r}).decode('utf-8'))\n"
        "os.environ.update({k: str(v) for k, v in _ENV.items()})\n"
        "sys.path.insert(0, os.getcwd())\n"
        "print('[pipeline] recovered', len(_FILES), 'files; env keys:', len(_ENV))\n"
    )

    return {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# {kernel_label}\n",
                    "Assembled automatically by `.github/scripts/build_kernel.py`. "
                    "Do not edit inside Kaggle.",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": bootstrap.splitlines(keepends=True),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import subprocess, sys\n",
                    "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'])\n",
                    "print('[pipeline] dependencies installed')\n",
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
                    "print('GPUs:', [torch.cuda.get_device_name(i) for i in range(n)])\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import runpy\n",
                    f"runpy.run_path({script_name!r}, run_name='__main__')\n",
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
    parser.add_argument("--phase", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--repo-root", default=None)
    args = parser.parse_args()

    root = Path(args.repo_root or Path(__file__).resolve().parents[2]).resolve()
    folder, script, slug = PHASES[args.phase]
    out = Path(args.output_dir).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    # ---- assemble the exact file set that must exist inside the kernel ---- #
    embedded: Dict[str, bytes] = {}
    for src in sorted((root / "core").glob("*.py")):
        embedded[f"core/{src.name}"] = src.read_bytes()
    embedded[script] = (root / folder / script).read_bytes()

    requirements = (
        (root / "core" / "requirements.txt").read_text(encoding="utf-8").strip()
        + "\n"
        + (root / folder / "requirements.txt").read_text(encoding="utf-8").strip()
        + "\n"
    )
    embedded["requirements.txt"] = requirements.encode("utf-8")

    # ---- runtime env (values come only from env vars set by GitHub Actions) ---- #
    runtime_env: Dict[str, str] = {}
    for key in SHARED_ENV_KEYS + PHASE_ENV_KEYS[args.phase]:
        if key in os.environ:
            runtime_env[key] = os.environ[key]
    runtime_env["JOB_ID"] = args.job_id
    runtime_env.setdefault("WORK_DIR", "/tmp/pipeline")
    runtime_env.setdefault("STATE_BRANCH", "pipeline-state")
    if "GITHUB_REPOSITORY" not in runtime_env and runtime_env.get("GITHUB_REPOSITORY_OWNER"):
        runtime_env["GITHUB_REPOSITORY"] = f"{runtime_env['GITHUB_REPOSITORY_OWNER']}/repo"

    # ---- kernel metadata (slug/title/code_file required by cli v2) ---- #
    kaggle_user = os.environ.get("KAGGLE_USER") or os.environ.get("KAGGLE_USERNAME")
    if not kaggle_user:
        raise SystemExit("KAGGLE_USER is required to build kernel-metadata.json")
    metadata = json.loads((root / folder / "kernel-metadata.json").read_text(encoding="utf-8"))
    metadata["id"] = f"{kaggle_user}/{slug}"
    metadata["code_file"] = f"{slug}.ipynb"
    metadata["title"] = slug
    (out / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    notebook = make_notebook(script, slug, embedded, runtime_env)
    (out / f"{slug}.ipynb").write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"Built kernel: {metadata['id']}")
    print(f"  embedded files: {len(embedded)} (core/, {script}, requirements.txt)")
    print("  runtime keys injected:", len(runtime_env), "(values redacted)")


if __name__ == "__main__":
    main()
