#!/usr/bin/env python3
"""Assemble ONE self-contained Kaggle notebook that runs the whole pipeline.

Unlike build_kernel.py (one kernel per phase with GitHub state handoffs), this
builder embeds every core module, all three stage scripts, the vision-reviewed
manifest and runtime config into a single notebook. The notebook then calls
``core.unified_pipeline.run_unified`` which runs perception -> review -> translation
-> synthesis in one process via a local handoff.

Only two GitHub calls remain in the whole run: seed the source video once and
publish the finished artifacts once.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
from pathlib import Path
from typing import Dict


SHARED_ENV_KEYS = [
    "GH_PAT_TOKEN", "GITHUB_REPOSITORY_OWNER", "GITHUB_REPOSITORY",
    "STATE_BRANCH", "STATE_PATH", "RELEASE_TAG_PREFIX", "HF_TOKEN",
    "SOURCE_VIDEO_ASSET", "GPU_IDS",
    "WHISPER_MODEL", "DEMUCS_MODEL", "WAV2VEC_MODEL", "SPEAKER_MODEL",
    "TRANSLATION_MODEL", "ALLOW_NONCOMMERCIAL_MT_FALLBACK", "VIENEU_FUSED_FRAME",
    "OCR_LANG", "OCR_USE_GPU", "VLM_MODEL", "TTS_MODEL",
    "MAX_CHARS_PER_LINE", "CHARS_PER_SECOND", "ATEMPO_MIN", "ATEMPO_MAX",
    "BGM_VOLUME", "FFMPEG_THREADS", "TTS_SAMPLE_RATE", "OCR_INTERVAL_SEC",
    "VLM_INTERVAL_SEC", "MAX_VISUAL_FRAMES", "PERCEPTION_TIMEOUT_SEC",
    "TRANSLATION_TIMEOUT_SEC", "SYNTHESIS_TTS_TIMEOUT_SEC", "MUX_TIMEOUT_SEC",
    "LOG_LEVEL",
]

STAGES = {
    "perception": "run_perception.py",
    "translation": "run_translation.py",
    "synthesis": "run_synthesis.py",
}


def _b64(data: bytes) -> str:
    # gzip first: the reviewed manifest (~380 KB) compresses to ~32 KB, keeping
    # the notebook well under Kaggle's SaveKernel body limit.
    import gzip
    return base64.b64encode(gzip.compress(data, 9)).decode("ascii")


def build(root: Path, output_dir: Path, job_id: str, reviewed_manifest: Path) -> tuple[Path, Path]:
    root = root.resolve()
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    embedded: Dict[str, bytes] = {}
    for src in sorted((root / "core").glob("*.py")):
        embedded[f"core/{src.name}"] = src.read_bytes()
    embedded["core/__init__.py"] = (root / "core" / "__init__.py").read_bytes()
    for folder, script in STAGES.items():
        embedded[f"{folder}/__init__.py"] = (root / folder / "__init__.py").read_bytes()
        embedded[f"{folder}/{script}"] = (root / folder / script).read_bytes()
    embedded["core/unified_pipeline.py"] = (root / "core" / "unified_pipeline.py").read_bytes()
    embedded["run_unified.py"] = (root / "run_unified.py").read_bytes()

    requirements = []
    for req in ["core/requirements.txt", "perception/requirements.txt",
                "translation/requirements.txt", "synthesis/requirements.txt"]:
        text = (root / req).read_text(encoding="utf-8").strip()
        if req.endswith("perception/requirements.txt"):
            # Kaggle now ships Python 3.13, where paddlepaddle-gpu 2.6.2 and
            # numpy<2 have no wheels. PaddleOCR 2.9.1's 2.x API works with
            # paddlepaddle 3.2.0 (CPU); paddleocr also pins numpy<=1.26.4.
            # OCR is ASR-gated over a few hundred frames, so CPU is acceptable.
            text = text.replace("numpy>=1.26.4,<2", "numpy>=1.26.4")
            text = text.replace("paddlepaddle-gpu==2.6.2", "paddlepaddle==3.2.0")
            text += "\nsetuptools>=68"
        # Kaggle pre-installs a newer scipy (built for numpy 2.x) whose
        # array_api_compat does `from numpy import *` and dies on the numpy
        # 1.26.4 that paddleocr forces, via `ModuleNotFoundError: numpy.rec`.
        # `scipy>=1.13` is already satisfied by that broken build, so pip kept
        # it. Pin to the newest scipy verified compatible with numpy 1.26.4 on
        # Python 3.13 (1.14.1 requires numpy>=1.23.5,<2.3). This replaces the
        # pre-installed build in every requirements file where it appears.
        text = text.replace("scipy>=1.13", "scipy==1.14.1")
        requirements.append(text)
    embedded["requirements.txt"] = ("\n".join(requirements) + "\n").encode("utf-8")
    embedded["perception_vision_reviewed_manifest.json"] = reviewed_manifest.read_bytes()

    runtime_env: Dict[str, str] = {}
    for key in SHARED_ENV_KEYS:
        if key in os.environ:
            runtime_env[key] = os.environ[key]
    runtime_env["JOB_ID"] = job_id
    runtime_env.setdefault("WORK_DIR", "/tmp/pipeline")
    runtime_env.setdefault("STATE_BRANCH", "pipeline-state")
    # Python 3.13 Kaggle images have no paddlepaddle-gpu wheel; run DB OCR on CPU.
    runtime_env["OCR_USE_GPU"] = "false"

    files_blob = _b64(json.dumps({p: _b64(b) for p, b in embedded.items()}).encode("utf-8"))
    env_blob = _b64(json.dumps(runtime_env).encode("utf-8"))
    bootstrap = (
        "import os, sys, json, base64, gzip\n"
        f"_FILES = json.loads(gzip.decompress(base64.b64decode({files_blob!r})).decode('utf-8'))\n"
        "for _p, _b in _FILES.items():\n"
        "    _dir = os.path.dirname(_p)\n"
        "    if _dir:\n"
        "        os.makedirs(_dir, exist_ok=True)\n"
        "    with open(_p, 'wb') as _f:\n"
        "        _f.write(gzip.decompress(base64.b64decode(_b)))\n"
        f"_ENV = json.loads(gzip.decompress(base64.b64decode({env_blob!r})).decode('utf-8'))\n"
        "os.environ.update({k: str(v) for k, v in _ENV.items()})\n"
        "sys.path.insert(0, os.getcwd())\n"
        "print('[unified] recovered', len(_FILES), 'files; env keys:', len(_ENV))\n"
    )

    notebook = {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": [
                "# AVDub unified pipeline\n",
                "Single kernel: perception -> frame-grounded review -> translation -> synthesis. "
                "Generated by `.github/scripts/build_unified_kernel.py`; do not edit inside Kaggle.\n",
            ]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
             "source": bootstrap.splitlines(keepends=True)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
             "source": [
                 "import subprocess, sys\n",
                 "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'])\n",
                 "# PaddleOCR 2.9.1 needs numpy<2 (imgaug uses np.sctypes), but Kaggle ships\n",
                 "# numpy 2.x. Downgrading in place leaves a mixed numpy whose lazy\n",
                 "# numpy.char/numpy.rec imports break scipy's `from numpy import *`.\n",
                 "# Kaggle's stock transformers (5.x) also broke the VLM AutoProcessor import\n",
                 "# and Qwen2ForCausalLM auto-class resolution in translation. pip uninstall\n",
                 "# of that stock build leaves stale model dirs behind; transformers 4.57.6\n",
                 "# builds its lazy class mapping by SCANNING the models/ dir on disk, so\n",
                 "# those leftovers silently drop AutoProcessor / Qwen2ForCausalLM while\n",
                 "# AutoTokenizer still works. Physically delete every transformers /\n",
                 "# tokenizers tree so the pinned install below is pristine.\n",
                 "import os as _os, glob as _glob, shutil as _shutil, site as _site\n",
                 "_purged = []\n",
                 "for _sp in list(_site.getsitepackages()) + [_site.getusersitepackages()]:\n",
                 "    for _pkg in ('transformers', 'tokenizers'):\n",
                 "        for _pat in (_pkg, _pkg + '-*.dist-info'):\n",
                 "            for _d in _glob.glob(_os.path.join(_sp, _pat)):\n",
                 "                if _os.path.isdir(_d):\n",
                 "                    _shutil.rmtree(_d, ignore_errors=True)\n",
                 "                    _purged.append(_os.path.basename(_d))\n",
                 "print('[unified] purged stale trees:', sorted(set(_purged)))\n",
                 "# Install the whole pinned stack in ONE force-reinstall. A separate second\n",
                 "# force-reinstall (v10) re-resolved numpy back to 2.5.5, and the sys.modules\n",
                 "# purge below then re-imported numpy 2.x, whose C extension crashes on\n",
                 "# re-init ('numpy.ufunc has no __module__'). Keeping every pin in one\n",
                 "# command makes the numpy 1.26.4 pin authoritative.\n",
                 "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',\n",
                 "                      '--force-reinstall', '--no-cache-dir',\n",
                 "                      'numpy==1.26.4', 'scipy==1.14.1',\n",
                 "                      'transformers==4.57.6', 'tokenizers==0.22.2',\n",
                 "                      'huggingface-hub==0.36.0', 'safetensors==0.5.3'])\n",
                 "# Kaggle pre-imports numpy/scipy/transformers at kernel startup, so `import`\n",
                 "# would hand back OLD cached modules even though pip replaced them on disk.\n",
                 "# Drop every cached module so the clean copies are reloaded.\n",
                 "for _m in [m for m in list(sys.modules)\n",
                 "           if m.split('.')[0] in ('numpy', 'scipy', 'transformers', 'tokenizers')]:\n",
                 "    del sys.modules[_m]\n",
                 "import numpy as _np, scipy as _sp\n",
                 "# Functional check, not a brittle version check: the stack works on a\n",
                 "# clean numpy 1.x (pinned) or a self-consistent numpy 2.x (shimmed for\n",
                 "# PaddleOCR). What must hold is that scipy imports cleanly.\n",
                 "from scipy.stats import lognorm  # noqa: F401 - proves numpy/scipy are consistent\n",
                 "from scipy.signal import resample_poly  # noqa: F401\n",
                 "from core.numpy_compat import ensure_numpy1_aliases\n",
                 "ensure_numpy1_aliases()  # no-op on numpy 1.x; patches imgaug alias on 2.x\n",
                 "import transformers as _tf\n",
                 "# Non-fatal diagnostics: report what actually loaded so a later worker\n",
                 "# failure can be attributed. Stage workers carry version-tolerant imports.\n",
                 "try:\n",
                 "    from transformers import AutoProcessor, Qwen2ForCausalLM  # noqa: F401\n",
                 "    _tf_symbols = 'ok'\n",
                 "except Exception as _e:\n",
                 "    _tf_symbols = f'{type(_e).__name__}: {str(_e)[:80]}'\n",
                 "print('[unified] dependencies installed; numpy', _np.__version__, 'scipy', _sp.__version__,\n",
                 "      'transformers', _tf.__version__, 'tf_symbols', _tf_symbols)\n",
             ]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
             "source": [
                 "import torch\n",
                 "n = torch.cuda.device_count()\n",
                 "assert n >= 2, f'This pipeline requires 2 GPUs, found {n}'\n",
                 "print('GPUs:', [torch.cuda.get_device_name(i) for i in range(n)])\n",
             ]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
             "source": [
                 "import runpy\n",
                 "runpy.run_path('run_unified.py', run_name='__main__')\n",
             ]},
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }

    kaggle_user = os.environ.get("KAGGLE_USER") or os.environ.get("KAGGLE_USERNAME") or "maithanhtu"
    slug = "avdub-unified"
    meta = {
        "id": f"{kaggle_user}/{slug}", "title": "avdub-unified",
        "language": "python", "kernel_type": "notebook", "is_private": "true",
        "enable_gpu": "true", "enable_internet": "true", "gpu_model": "nvidiaT4x2",
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
        "code_file": f"{slug}.ipynb",
    }
    (output_dir / "kernel-metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    notebook_path = output_dir / f"{slug}.ipynb"
    notebook_path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Built unified kernel: {meta['id']}")
    print(f"  embedded files: {len(embedded)}")
    print(f"  runtime keys: {len(runtime_env)} (values redacted)")
    return notebook_path, output_dir / "kernel-metadata.json"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job-id", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--repo-root", default=None)
    p.add_argument("--reviewed-manifest", default=None)
    args = p.parse_args()
    root = Path(args.repo_root or Path(__file__).resolve().parents[2]).resolve()
    reviewed = Path(args.reviewed_manifest or root / "perception_vision_reviewed_manifest.json")
    build(root, Path(args.output_dir).resolve(), args.job_id, reviewed)


if __name__ == "__main__":
    main()
