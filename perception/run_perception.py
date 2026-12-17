#!/usr/bin/env python3
"""PHASE 1 - Multimodal Perception & Audio Separation.

GPU layout (2x NVIDIA T4 15GB):
  cuda:0  faster-whisper large-v3 (FP16) -> word timestamps + transcript
          Demucs htdemucs (subprocess)   -> vocals.wav / no_vocals.wav
          wav2vec2 embeddings            -> coarse speaker clusters + ref WAVs
  cuda:1  PaddleOCR (hardsub) + Qwen-VL 4B (scene/character context)

Outputs:
  - Release assets: no_vocals.wav, vocals.wav, ref_speaker_X.wav
  - pipeline-state: state/jobs/<job>/perception_raw.json
  - repository_dispatch "perception_done" -> triggers Translation phase

Both GPU workers run concurrently in separate spawn processes. Each worker sees
its own physical card remapped to cuda:0 via CUDA_VISIBLE_DEVICES.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import soundfile as sf

from core.config import (
    DONE_EVENTS,
    FAILURE_EVENT,
    STATUS_FAILED,
    STATUS_PERCEPTION_COMPLETED,
    STATUS_PERCEPTION_RUNNING,
    Settings,
)
from core.github_sync import GitHubClient
from core.telegram_notifier import TelegramNotifier
from core.utils import empty_cache, logger, run_on_gpus, utcnow_iso

PHASE = 1

# Standalone PaddleOCR program run in its own subprocess. Kaggle's Python 3.13
# ``paddlepaddle`` wheel is CPU-only; initialising it with ``device="gpu:0"``
# segfaults (native crash with no Python traceback). Running OCR in an isolated
# subprocess on CPU contains any such crash and keeps the visual worker alive.
_OCR_CHILD_CODE = r'''
import sys, json
import cv2
try:
    from paddleocr import PaddleOCR
    try:
        ocr = PaddleOCR(lang="en", device="cpu")
    except Exception:
        ocr = PaddleOCR(lang="en", use_gpu=False)
except Exception:
    ocr = None  # OCR unavailable -> emit empty timeline, do not crash

video, out, interval = sys.argv[1], sys.argv[2], float(sys.argv[3])
timeline = []
if ocr is not None:
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = total / fps if fps else 0.0
    t = 0.0
    while t < dur:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if ok:
            try:
                res = ocr.predict(frame) if hasattr(ocr, "predict") else ocr.ocr(frame, cls=True)
            except Exception:
                res = None
            texts = []
            for it in (res or []):
                if isinstance(it, dict):
                    texts += [str(x).strip() for x in (it.get("rec_texts") or []) if str(x).strip()]
                else:
                    for line in (it or []):
                        try:
                            tx = line[1][0] if isinstance(line[1], (list, tuple)) else line[1]
                        except Exception:
                            continue
                        if str(tx).strip():
                            texts.append(str(tx).strip())
            if texts:
                joined = " | ".join(dict.fromkeys(texts))
                if not timeline or timeline[-1]["text"] != joined:
                    timeline.append({"time": round(t, 2), "text": joined[:400]})
        t += interval
    cap.release()
json.dump(timeline, open(out, "w"))
'''


# =========================================================================== #
# Helpers (parent process)
# =========================================================================== #
def _run(cmd: List[str], *, timeout: int = 3600) -> None:
    logger.info("Running: %s", " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True, timeout=timeout)


def ensure_cuda_runtime() -> None:
    """Preload CUDA libs so ctranslate2's dlopen('libcublas.so.12') resolves.

    On Kaggle, ctranslate2 (faster-whisper backend) fails with
    ``Library libcublas.so.12 is not found or cannot be loaded`` even though
    torch works, because the CUDA libraries shipped with torch / pip nvidia
    wheels are not on the dynamic loader's search path for the spawned worker.
    Loading them by absolute path with RTLD_GLOBAL puts them in the process so
    a later dlopen by soname resolves immediately. Safe no-op if none found.
    """
    import ctypes
    import glob

    search_dirs: List[str] = []
    try:
        import torch

        search_dirs.append(str(Path(torch.__file__).parent / "lib"))
    except Exception:  # pragma: no cover - torch always present in GPU kernel
        pass
    search_dirs += [
        "/usr/local/cuda/lib64",
        "/usr/lib/x86_64-linux-gnu",
    ]
    # pip nvidia wheels scatter the libs across site-packages/nvidia/*
    try:
        import site

        for sp in site.getsitepackages():
            search_dirs += glob.glob(str(Path(sp) / "nvidia" / "*" / "lib"))
    except Exception:  # pragma: no cover
        pass

    sonames = ("libcublas.so.12", "libcublasLt.so.12", "libcudnn.so.9", "libcudnn.so.8")
    loaded: List[str] = []
    for d in search_dirs:
        for so in sonames:
            for path in sorted(glob.glob(str(Path(d) / (so + "*")))):
                if path in loaded:
                    continue
                try:
                    ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                    loaded.append(path)
                except OSError:
                    continue
    if loaded:
        logger.info("[cuda] preloaded %d CUDA libs for ctranslate2", len(loaded))


def _extract_audio(video: Path, out_wav: Path) -> Path:
    """Decode the source video to a clean stereo PCM WAV with ffmpeg (CPU)."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required on PATH")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", video, "-vn",
            "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le",
            out_wav,
        ]
    )
    return out_wav


def _nearest(items: List[Dict[str, Any]], ts: float, key: str = "time", radius: float = 0.75) -> List[Any]:
    return [it.get("text", it) for it in items if abs(float(it.get(key, 1e9)) - ts) <= radius]


def _parse_json_loose(text: str) -> Dict[str, Any]:
    """Strip markdown fences and return the first JSON object found."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return {}
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {}


# =========================================================================== #
# WORKER A - cuda:0 : ASR + demucs + speaker-reference extraction
# =========================================================================== #
def worker_audio(chunk: List[Dict[str, Any]], **cfg: Any) -> List[Dict[str, Any]]:
    import numpy as np
    import torch

    ensure_cuda_runtime()
    from faster_whisper import WhisperModel

    work = Path(cfg["work_dir"])
    audio_path = Path(cfg["audio_path"])

    # ---------- 1. Whisper-large-v3, FP16 -------------------------------- #
    # faster-whisper's internal PyAV decoder is version-sensitive: recent
    # releases call av.open(..., metadata_errors="ignore") which some PyAV
    # builds reject ("unexpected keyword argument 'metadata_errors'"). Decoding
    # ourselves into a 16 kHz mono float32 ndarray makes faster-whisper bypass
    # PyAV entirely — ndarray input goes straight to the feature extractor.
    raw_audio, raw_sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    if raw_audio.shape[1] > 1:
        raw_audio = raw_audio.mean(axis=1)
    if raw_sr != 16000:
        import librosa

        raw_audio = librosa.resample(raw_audio, orig_sr=raw_sr, target_sr=16000)

    def _transcribe(device: str, compute_type: str):
        model = WhisperModel(cfg["whisper_model"], device=device, compute_type=compute_type)
        return model, model.transcribe(
            raw_audio,
            beam_size=5,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400},
        )

    # ctranslate2 expects device="cuda" (not "cuda:0"). CUDA_VISIBLE_DEVICES
    # already pins this worker to a single physical card. If the CUDA runtime
    # cannot be resolved (occasional Kaggle loader issue), fall back to CPU int8
    # so the run still produces output rather than failing the whole job.
    try:
        logger.info("[cuda:0] loading Whisper %s (float16)", cfg["whisper_model"])
        whisper, (seg_iter, info) = _transcribe("cuda", "float16")
    except Exception as cuda_exc:  # noqa: BLE001 - deliberate graceful fallback
        logger.warning("[cuda:0] Whisper CUDA init failed (%s); retrying on CPU int8", str(cuda_exc)[:200])
        empty_cache()
        whisper, (seg_iter, info) = _transcribe("cpu", "int8")
    segments: List[Dict[str, Any]] = []
    for idx, seg in enumerate(seg_iter):
        segments.append(
            {
                "index": idx,
                "start": round(float(seg.start), 3),
                "end": round(float(seg.end), 3),
                "text": (seg.text or "").strip(),
                "words": [
                    {
                        "word": w.word,
                        "start": round(float(w.start), 3),
                        "end": round(float(w.end), 3),
                        "probability": round(float(w.probability), 3),
                    }
                    for w in (seg.words or [])
                ],
            }
        )
    language = getattr(info, "language", None)
    logger.info("[cuda:0] Whisper produced %d segments (lang=%s)", len(segments), language)
    del whisper, seg_iter
    empty_cache()

    # ---------- 2. Demucs htdemucs -> vocals / no_vocals ------------------ #
    stem_dir = work / "stems"
    stem_dir.mkdir(parents=True, exist_ok=True)
    logger.info("[cuda:0] running Demucs %s", cfg["demucs_model"])
    demucs_cmd = [
        sys.executable, "-m", "demucs",
        "--two-stems=vocals",
        "-n", cfg["demucs_model"],
        "-d", "cuda:0",
        "-o", stem_dir,
        audio_path,
    ]
    try:
        _run(demucs_cmd, timeout=7200)
    except subprocess.CalledProcessError as gpu_exc:  # graceful CPU fallback
        logger.warning("[cuda:0] Demucs GPU run failed (%s); retrying on CPU", str(gpu_exc)[:200])
        shutil.rmtree(stem_dir / cfg["demucs_model"], ignore_errors=True)
        demucs_cmd[demucs_cmd.index("-d") + 1] = "cpu"
        _run(demucs_cmd, timeout=7200)
    model_stem_dir = stem_dir / cfg["demucs_model"] / audio_path.stem
    vocals_src = model_stem_dir / "vocals.wav"
    no_vocals_src = model_stem_dir / "no_vocals.wav"
    if not vocals_src.is_file() or not no_vocals_src.is_file():
        raise FileNotFoundError(f"Demucs stems missing under {model_stem_dir}")

    vocals_path = work / "vocals.wav"
    no_vocals_path = work / "no_vocals.wav"
    shutil.copy2(vocals_src, vocals_path)
    shutil.copy2(no_vocals_src, no_vocals_path)
    del vocals_src, no_vocals_src
    empty_cache()

    # ---------- 3. wav2vec2 embeddings -> coarse clusters + ref WAVs ----- #
    from transformers import AutoModel, AutoProcessor

    vocals, sr = sf.read(str(vocals_path), always_2d=True)
    if vocals.shape[1] > 1:
        vocals = vocals.mean(axis=1)
    target_sr = 16000
    if sr != target_sr:
        import librosa

        vocals = librosa.resample(vocals, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    vocals = vocals.astype("float32")

    candidates: List[Dict[str, Any]] = []
    for seg in segments:
        s, e = int(seg["start"] * sr), int(seg["end"] * sr)
        clip = vocals[s:e]
        if len(clip) < int(0.8 * sr):
            continue
        rms = float(np.sqrt(np.mean(clip ** 2) + 1e-12))
        candidates.append({"segment": seg["index"], "clip": clip, "rms": rms})

    clusters: List[Dict[str, Any]] = []
    embedding_by_candidate: List[np.ndarray] = []
    if candidates:
        logger.info("[cuda:0] loading wav2vec2 for %d voice candidates", len(candidates))
        processor = AutoProcessor.from_pretrained(cfg["wav2vec_model"])
        encoder = AutoModel.from_pretrained(cfg["wav2vec_model"]).to("cuda:0").eval()
        max_len = int(10 * sr)

        for start in range(0, len(candidates), 8):
            batch = candidates[start : start + 8]
            arrays = []
            for item in batch:
                clip = item["clip"][:max_len]
                if len(clip) < max_len:
                    clip = np.pad(clip, (0, max_len - len(clip)))
                arrays.append(clip)
            inputs = processor(
                np.stack(arrays), sampling_rate=sr, return_tensors="pt", padding=True
            )
            inputs = {k: v.to("cuda:0") for k, v in inputs.items()}
            with torch.inference_mode():
                hidden = encoder(**inputs).last_hidden_state
            pooled = hidden.mean(dim=1).float().cpu().numpy()
            norms = np.linalg.norm(pooled, axis=1, keepdims=True) + 1e-9
            embedding_by_candidate.extend((pooled / norms).tolist())
        del encoder, processor
        empty_cache()

        from sklearn.cluster import AgglomerativeClustering

        matrix = np.asarray(embedding_by_candidate)
        if len(matrix) == 1:
            labels = np.zeros(1, dtype=int)
        else:
            model = AgglomerativeClustering(
                n_clusters=None, distance_threshold=0.62, metric="cosine", linkage="average"
            )
            labels = model.fit_predict(matrix)
            if len(set(labels.tolist())) > 8:  # cap runaway clusters
                labels = AgglomerativeClustering(
                    n_clusters=8, metric="cosine", linkage="average"
                ).fit_predict(matrix)

        for lab in sorted(set(labels.tolist())):
            members = [c for c, l in zip(candidates, labels.tolist()) if l == lab]
            # Prefer clips between 3-8s with stable energy; fall back to longest.
            scored = []
            for m in members:
                dur = len(m["clip"]) / sr
                in_range = 3.0 <= dur <= 8.0
                stability = float(np.std(np.abs(m["clip"][: sr]) + 1e-9))
                score = (2.0 if in_range else 0.0) + m["rms"] - 0.5 * stability
                scored.append((score, m))
            scored.sort(key=lambda t: t[0], reverse=True)
            best = scored[0][1]
            clip = best["clip"][: int(8 * sr)]
            if len(clip) < int(3 * sr):
                clip = np.pad(clip, (0, int(3 * sr) - len(clip)))
            ref_name = f"ref_speaker_{lab}.wav"
            sf.write(str(work / ref_name), clip, sr, subtype="PCM_16")
            clusters.append(
                {
                    "id": f"S{lab}",
                    "ref_wav": ref_name,
                    "segment_indices": [m["segment"] for m in members],
                    "candidate_count": len(members),
                    "duration_sec": round(len(clip) / sr, 3),
                }
            )

    cluster_of_segment = {
        seg_idx: cluster["id"] for cluster in clusters for seg_idx in cluster["segment_indices"]
    }
    for seg in segments:
        seg["speaker_cluster_hint"] = cluster_of_segment.get(seg["index"], "S0")

    return [
        {
            "index": chunk[0]["index"],
            "payload": {
                "language": language,
                "duration_sec": round(float(getattr(info, "duration", 0.0) or 0.0), 3),
                "segments": segments,
                "speaker_clusters": clusters,
                "stems": {
                    "vocals": str(vocals_path),
                    "no_vocals": str(no_vocals_path),
                },
            },
        }
    ]


# =========================================================================== #
# WORKER B - cuda:1 : PaddleOCR hardsub + Qwen-VL scene context
# =========================================================================== #
def worker_visual(chunk: List[Dict[str, Any]], **cfg: Any) -> List[Dict[str, Any]]:
    import cv2
    import torch
    from PIL import Image

    work = Path(cfg["work_dir"])
    video_path = str(cfg["video_path"])
    ocr_interval = float(cfg.get("ocr_interval_sec", 2.0))
    vlm_interval = float(cfg.get("vlm_interval_sec", 6.0))
    max_frames = int(cfg.get("max_visual_frames", 60))

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / fps if fps else 0.0

    def frame_at(ts: float):
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000)
        ok, frame = cap.read()
        if not ok:
            return None
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # ---------- 1. PaddleOCR on sampled frames ---------------------------- #
    # Run OCR in an isolated CPU subprocess. Kaggle's py3.13 paddlepaddle wheel
    # is CPU-only and segfaults when asked for gpu:0, which killed the whole
    # visual worker. The subprocess contains any native crash; on failure we
    # simply emit an empty OCR timeline and continue with VLM analysis.
    ocr_timeline: List[Dict[str, Any]] = []
    ocr_out = work / "ocr_timeline.json"
    try:
        _run(
            [
                sys.executable, "-c", _OCR_CHILD_CODE,
                video_path, str(ocr_out), str(ocr_interval),
            ],
            timeout=1800,
        )
        if ocr_out.is_file():
            ocr_timeline = json.loads(ocr_out.read_text(encoding="utf-8"))
    except Exception as ocr_exc:  # noqa: BLE001 - OCR is best-effort
        logger.warning("[cuda:1] OCR skipped (%s); continuing without hardsub text", str(ocr_exc)[:200])
    logger.info("[cuda:1] OCR collected %d unique frame texts", len(ocr_timeline))

    # ---------- 2. Qwen-VL 4B scene / character analysis ------------------ #
    import transformers
    from transformers import AutoProcessor

    try:
        from qwen_vl_utils import process_vision_info
    except ImportError:  # minimal fallback
        def process_vision_info(messages):
            images = [
                part["image"]
                for msg in messages
                for part in msg["content"]
                if part.get("type") == "image"
            ]
            return images, None

    visual_timeline: List[Dict[str, Any]] = []
    vlm = None
    processor = None
    try:
        logger.info("[cuda:1] loading VLM %s (fp16)", cfg["vlm_model"])
        processor = AutoProcessor.from_pretrained(
            cfg["vlm_model"], min_pixels=256 * 28 * 28, max_pixels=768 * 28 * 28
        )
        # transformers renamed Qwen2-VL's auto class across versions. Try each
        # known loader so a pin bump does not break the kernel at runtime.
        loader_errors: List[str] = []
        for loader_name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
            loader_cls = getattr(transformers, loader_name, None)
            if loader_cls is None:
                continue
            try:
                vlm = loader_cls.from_pretrained(
                    cfg["vlm_model"], torch_dtype=torch.float16, device_map={"": "cuda:0"}
                )
                logger.info("[cuda:1] VLM loaded via %s", loader_name)
                break
            except Exception as exc:  # noqa: BLE001 - try next loader
                loader_errors.append(f"{loader_name}: {type(exc).__name__}: {exc}")
        if vlm is None:
            raise RuntimeError("Cannot load VLM with any known loader: " + " | ".join(loader_errors))
        vlm = vlm.eval()

        prompt = (
            "Analyze this frame from a film at timestamp {ts:.1f}s. "
            "Return ONLY a JSON object with this schema: "
            '{{"scene":"short scene description","speakers":['
            '{{"description":"appearance, clothing, hair", "gender":"male|female|unknown", '
            '"age_range":"child|teen|young adult|adult|senior", "emotion":"neutral|happy|sad|angry|fearful", '
            '"action":"what the character is doing"}}]}}. '
            "Describe on-screen characters that could be speaking. Be concise."
        )
        sample_step = max(vlm_interval, duration / max_frames if duration else vlm_interval)
        ts = 0.0
        while ts < duration and len(visual_timeline) < max_frames:
            frame = frame_at(ts)
            if frame is not None:
                image = Image.fromarray(frame)
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image},
                            {"type": "text", "text": prompt.format(ts=ts)},
                        ],
                    }
                ]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                images, videos = process_vision_info(messages)
                inputs = processor(
                    text=[text], images=images, videos=videos, padding=True, return_tensors="pt"
                ).to("cuda:0")
                with torch.inference_mode():
                    generated = vlm.generate(**inputs, max_new_tokens=220, do_sample=False)
                decoded = processor.batch_decode(
                    generated[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
                )[0]
                parsed = _parse_json_loose(decoded)
                visual_timeline.append(
                    {
                        "time": round(ts, 2),
                        "scene": str(parsed.get("scene", ""))[:300],
                        "speakers": parsed.get("speakers", [])[:4],
                    }
                )
            ts += sample_step
    except Exception as vlm_exc:  # noqa: BLE001 - VLM is best-effort context
        logger.warning("[cuda:1] VLM analysis skipped (%s); continuing without scene context", str(vlm_exc)[:200])
    finally:
        cap.release()
        del vlm, processor
        empty_cache()
    logger.info("[cuda:1] VLM analysed %d frames", len(visual_timeline))

    return [
        {
            "index": chunk[0]["index"],
            "payload": {
                "ocr_timeline": ocr_timeline,
                "visual_timeline": visual_timeline,
                "video_duration_sec": round(duration, 3),
            },
        }
    ]


# =========================================================================== #
# Orchestration (parent)
# =========================================================================== #
def run(job_id: str, settings: Settings) -> None:
    gh = GitHubClient(settings)
    tg = TelegramNotifier.from_settings(settings)
    tag = settings.release_tag(job_id)
    work = settings.work_dir / job_id / "perception"
    work.mkdir(parents=True, exist_ok=True)

    gh.update_job(
        job_id, {}, phase=PHASE, status=STATUS_PERCEPTION_RUNNING,
        message="Perception phase started on 2x T4",
    )
    tg.phase_started(PHASE, job_id, "Whisper+Demucs on cuda:0 | OCR+Qwen-VL on cuda:1")

    try:
        job = gh.get_job(job_id)
        asset_name = job.get("source_video_asset") or settings.source_video_asset
        video_path = gh.download_asset(tag, asset_name, work / "source.mp4")
        audio_path = _extract_audio(video_path, work / "original.wav")

        cfg: Dict[str, Any] = {
            "work_dir": str(work),
            "video_path": str(video_path),
            "audio_path": str(audio_path),
            "whisper_model": settings.whisper_model,
            "demucs_model": settings.demucs_model,
            "wav2vec_model": settings.wav2vec_model,
            "ocr_lang": settings.ocr_lang,
            "vlm_model": settings.vlm_model,
            "ocr_interval_sec": float(os.environ.get("OCR_INTERVAL_SEC", "2.0")),
            "vlm_interval_sec": float(os.environ.get("VLM_INTERVAL_SEC", "6.0")),
            "max_visual_frames": int(os.environ.get("MAX_VISUAL_FRAMES", "60")),
        }
        tasks = [
            {"index": 0, "kind": "audio"},
            {"index": 1, "kind": "visual"},
        ]
        results = run_on_gpus(
            __name__,
            {settings.gpus[0]: "worker_audio", settings.gpus[1]: "worker_visual"},
            tasks,
            gpus=settings.gpus[:2],
            timeout=int(os.environ.get("PERCEPTION_TIMEOUT_SEC", "10800")),
            module_path=str(Path(__file__).resolve()),
            **cfg,
        )
        audio_res = next(r["payload"] for r in results if r["index"] == 0)
        visual_res = next(r["payload"] for r in results if r["index"] == 1)

        # ---- merge multimodal evidence into one script-ready document ---- #
        merged_segments = []
        for seg in audio_res["segments"]:
            mid = (seg["start"] + seg["end"]) / 2
            merged_segments.append(
                {
                    **seg,
                    "ocr_text": _nearest(visual_res["ocr_timeline"], mid, radius=1.2),
                    "visual_context": next(
                        (
                            v
                            for v in visual_res["visual_timeline"]
                            if abs(v["time"] - mid) <= 4.0
                        ),
                        {},
                    ),
                }
            )

        perception_doc = {
            "job_id": job_id,
            "created_at": utcnow_iso(),
            "language_detected": audio_res["language"],
            "duration_sec": audio_res["duration_sec"] or visual_res["video_duration_sec"],
            "segments": merged_segments,
            "speaker_clusters": audio_res["speaker_clusters"],
            "ocr_timeline": visual_res["ocr_timeline"],
            "visual_timeline": visual_res["visual_timeline"],
            "artifacts": {
                "no_vocals": "no_vocals.wav",
                "vocals": "vocals.wav",
                "reference_wavs": [c["ref_wav"] for c in audio_res["speaker_clusters"]],
            },
        }
        local_json = work / "perception_raw.json"
        local_json.write_text(json.dumps(perception_doc, ensure_ascii=False, indent=2), encoding="utf-8")

        # ---- upload artifacts to the job release ---- #
        upload_names = ["no_vocals.wav", "vocals.wav"] + perception_doc["artifacts"]["reference_wavs"]
        for name in upload_names:
            gh.upload_asset(tag, work / name, name=name)

        # ---- commit state and hand over to Translation phase ---- #
        script_path = settings.state_script_path(job_id, "perception_raw.json")
        gh.write_json(script_path, perception_doc, f"[dubflow] perception_raw.json for {job_id}")
        gh.update_job(
            job_id,
            {
                "artifacts": {
                    "no_vocals": "no_vocals.wav",
                    "vocals": "vocals.wav",
                    "reference_wavs": perception_doc["artifacts"]["reference_wavs"],
                },
                "scripts": {"perception_raw": script_path},
                "detected_language": audio_res["language"],
                "speaker_count": len(audio_res["speaker_clusters"]),
            },
            phase=PHASE,
            status=STATUS_PERCEPTION_COMPLETED,
            message=f"Perception phase complete: {len(merged_segments)} segments, "
                    f"{len(audio_res['speaker_clusters'])} speaker clusters",
        )
        gh.send_dispatch(
            DONE_EVENTS[PHASE],
            {
                "job_id": job_id,
                "next_phase": 2,
                "script": script_path,
                "release_tag": tag,
                "speaker_count": len(audio_res["speaker_clusters"]),
            },
        )
        tg.phase_completed(
            PHASE, job_id,
            f"{len(merged_segments)} segments | {len(audio_res['speaker_clusters'])} speakers | "
            f"dispatch -> {DONE_EVENTS[PHASE]}",
        )
    except Exception as exc:  # noqa: BLE001 - boundary handler
        try:
            gh.update_job(
                job_id, {"error": f"{type(exc).__name__}: {exc}"},
                phase=PHASE, status=STATUS_FAILED, message="Perception phase failed",
            )
            gh.send_dispatch(FAILURE_EVENT, {"job_id": job_id, "phase": PHASE, "error": str(exc)[:500]})
        except Exception as state_exc:  # pragma: no cover
            logger.error("Failed to persist failure state: %s", state_exc)
        tg.phase_failed(PHASE, job_id, exc)
        raise
    finally:
        empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", default=os.environ.get("JOB_ID"))
    args, _unknown = parser.parse_known_args()  # ignore Jupyter/papermill injected argv
    settings = Settings.from_env(phase=PHASE)
    if args.job_id:
        settings.job_id = args.job_id
    run(settings.require_job_id(), settings)


if __name__ == "__main__":
    main()
