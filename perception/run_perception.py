#!/usr/bin/env python3
"""PHASE 1 - Multimodal Perception & Audio Separation.

GPU layout (2x NVIDIA T4 15GB):
  cuda:0  faster-whisper large-v3 (FP16) -> word timestamps + transcript
          Demucs htdemucs (subprocess)   -> vocals.wav / no_vocals.wav
          WavLM speaker embeddings       -> audio turns + ref WAVs
  cuda:1  YuNet/SFace face tracking concurrently with the audio worker;
          then PaddleOCR DB + Qwen-VL after ASR timestamps are available.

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

    if cfg.get("perception_checkpoint"):
        from core.audio_identity import diarize
        cached = json.loads(Path(cfg["perception_checkpoint"]).read_text())
        vocals_path, no_vocals_path = work / "vocals.wav", work / "no_vocals.wav"
        audio, sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if sr != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            sr = 16000
        result = diarize(audio, sr, cached["asr_segments"], cfg["speaker_model"], work, cfg.get("expected_speakers"))
        return [{"index": chunk[0]["index"], "payload": {"language": cached["language_detected"],
            "duration_sec": cached["duration_sec"], "segments": cached["asr_segments"],
            "speaker_clusters": result["clusters"], "speaker_turns": result["turns"],
            "diarization": {k: v for k, v in result.items() if k not in ("turns", "clusters")},
            "stems": {"vocals": str(vocals_path), "no_vocals": str(no_vocals_path)}}}]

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

    # Speaker-trained embeddings replace pooled ASR hidden states.
    from core.audio_identity import diarize
    vocals, sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
    vocals = vocals.mean(axis=1)
    if sr != 16000:
        import librosa
        vocals = librosa.resample(vocals, orig_sr=sr, target_sr=16000)
        sr = 16000
    identity = diarize(vocals, sr, segments, cfg["speaker_model"], work, cfg.get("expected_speakers"))
    clusters = identity["clusters"]
    return [
        {
            "index": chunk[0]["index"],
            "payload": {
                "language": language,
                "duration_sec": round(float(getattr(info, "duration", 0.0) or 0.0), 3),
                "segments": segments,
                "speaker_clusters": clusters,
                "speaker_turns": identity["turns"],
                "diarization": {k: v for k, v in identity.items() if k not in ("turns", "clusters")},
                "stems": {
                    "vocals": str(vocals_path),
                    "no_vocals": str(no_vocals_path),
                },
            },
        }
    ]


# =========================================================================== #
# WORKER B - cuda:1 : independent face tracking (no text recognition)
# =========================================================================== #
def worker_visual(chunk: List[Dict[str, Any]], **cfg: Any) -> List[Dict[str, Any]]:
    from core.vision_identity import collect_visual
    work = Path(cfg["work_dir"])
    if cfg.get("perception_checkpoint"):
        from core.face_reconcile import reconcile
        cached = json.loads(Path(cfg["perception_checkpoint"]).read_text())
        visual = {k: cached[k] for k in ("face_registry", "face_timeline")}
        visual.update(video_duration_sec=cached["duration_sec"], ocr_timeline=[], visual_timeline=[])
        visual = reconcile(visual, work, cfg["assets_base"])
        # Old full-video OCR must not bypass the new ASR-only policy.
        return [{"index": chunk[0]["index"], "payload": visual}]
    visual = collect_visual(str(cfg["video_path"]), work)
    return [{"index": chunk[0]["index"], "payload": visual}]


def worker_speech_ocr(chunk: List[Dict[str, Any]], **cfg: Any) -> List[Dict[str, Any]]:
    """Run only after ASR has supplied source speech timestamps."""
    from core.speech_ocr import collect_speech_ocr
    task = chunk[0]
    visual = task["visual"]
    visual.update(collect_speech_ocr(str(cfg["video_path"]), Path(cfg["work_dir"]),
        task["asr_segments"], interval=cfg["ocr_interval_sec"], lang=cfg["ocr_lang"],
        use_gpu=cfg["ocr_use_gpu"]))
    return [{"index": task["index"], "payload": visual}]


def worker_visual_labels(chunk: List[Dict[str, Any]], **cfg: Any) -> List[Dict[str, Any]]:
    """A separate process releases Paddle's native GPU memory before Qwen loads."""
    from core.vision_identity import enrich_labels
    task = chunk[0]
    visual = task["visual"]
    try:
        # Text-bearing VLM interpretation also uses only the gated frames.
        times = visual["ocr_sampling"]["sampled_timestamps"]
        visual["visual_timeline"] = enrich_labels(str(cfg["video_path"]), visual,
            cfg["vlm_model"], cfg.get("max_visual_frames", 40), sample_times=times)
        visual["visual_enrichment_status"] = "complete" if times else "skipped_no_speech_frames"
    except Exception as exc:
        logger.warning("Visual labels unavailable: %s", exc)
        visual["visual_timeline"] = []
        visual["visual_enrichment_status"] = "failed"
        visual["visual_enrichment_error"] = str(exc)[:500]
    return [{"index": task["index"], "payload": visual}]


# =========================================================================== #
# Orchestration (parent)
# =========================================================================== #
def run(job_id: str, settings: Settings, gh=None, tg=None) -> None:
    gh = gh if gh is not None else GitHubClient(settings)
    tg = tg if tg is not None else TelegramNotifier.from_settings(settings)
    tag = settings.release_tag(job_id)
    work = settings.work_dir / job_id / "perception"
    work.mkdir(parents=True, exist_ok=True)

    gh.update_job(
        job_id, {}, phase=PHASE, status=STATUS_PERCEPTION_RUNNING,
        message="Perception phase started on 2x T4",
    )
    tg.phase_started(PHASE, job_id, "Audio + faces in parallel; PaddleOCR DB runs after ASR, inside speech timestamps only")

    try:
        job = gh.get_job(job_id)
        asset_name = job.get("source_video_asset") or settings.source_video_asset
        video_path = gh.download_asset(tag, asset_name, work / "source.mp4")
        checkpoint_path = None
        if job.get("reuse_perception_checkpoint"):
            checkpoint = gh.read_json(settings.state_script_path(job_id, "perception_checkpoint.json"))
            if not checkpoint:
                raise ValueError("Requested perception checkpoint is missing")
            checkpoint_path = work / "perception_checkpoint.json"
            checkpoint_path.write_text(json.dumps(checkpoint, ensure_ascii=False))
            for name in ("vocals.wav", "no_vocals.wav"):
                gh.download_asset(tag, name, work / name)
            audio_path = work / "vocals.wav"
        else:
            audio_path = _extract_audio(video_path, work / "original.wav")

        cfg: Dict[str, Any] = {
            "work_dir": str(work),
            "video_path": str(video_path),
            "audio_path": str(audio_path),
            "whisper_model": settings.whisper_model,
            "demucs_model": settings.demucs_model,
            "speaker_model": job.get("speaker_model") or os.environ.get("SPEAKER_MODEL", "microsoft/wavlm-base-plus-sv"),
            "perception_checkpoint": str(checkpoint_path) if checkpoint_path else None,
            "assets_base": f"https://github.com/{settings.repo_slug}/releases/download/{tag}",
            "expected_speakers": job.get("expected_speakers"),
            "ocr_lang": settings.ocr_lang,
            "vlm_model": settings.vlm_model,
            "ocr_interval_sec": float(os.environ.get("OCR_INTERVAL_SEC", "0.25")),
            "ocr_use_gpu": os.environ.get("OCR_USE_GPU", "true").lower() not in ("false", "0", "no"),
            "vlm_interval_sec": float(os.environ.get("VLM_INTERVAL_SEC", "6.0")),
            "max_visual_frames": int(os.environ.get("MAX_VISUAL_FRAMES", "40")),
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
        # ASR is a hard dependency for OCR; do not scan first and filter later.
        ocr_results = run_on_gpus(__name__, "worker_speech_ocr",
            [{"index": 0, "visual": visual_res, "asr_segments": audio_res["segments"]}],
            gpus=[settings.gpus[1]], timeout=int(os.environ.get("PERCEPTION_TIMEOUT_SEC", "10800")),
            module_path=str(Path(__file__).resolve()), **cfg)
        visual_res = ocr_results[0]["payload"]
        label_results = run_on_gpus(__name__, "worker_visual_labels",
            [{"index": 0, "visual": visual_res}], gpus=[settings.gpus[1]],
            timeout=int(os.environ.get("PERCEPTION_TIMEOUT_SEC", "10800")),
            module_path=str(Path(__file__).resolve()), **cfg)
        visual_res = label_results[0]["payload"]

        from core.identity import refine_dialogue, fuse_identities, quality_report
        from core.vision_identity import classify_dialogue_by_asr
        classify_dialogue_by_asr(visual_res["ocr_timeline"], audio_res["segments"])
        reviewed = job.get("reviewed_character_evidence")
        if reviewed:
            from core.character_evidence import track_enrolled, attach_reviewed_evidence
            from core.audio_reference import compare_original_audio
            enrolled = track_enrolled(str(video_path), work, reviewed["character_enrollments"])
            visual_res.update(enrolled)
            refined = refine_dialogue(audio_res["segments"], [], visual_res["ocr_timeline"])
            original_path = _extract_audio(video_path, work / "reference_original.wav")
            original, original_sr = sf.read(str(original_path), dtype="float32", always_2d=True)
            comparison = compare_original_audio(original, original_sr, refined,
                reviewed["speaker_face_anchors"], work / "reference_model", device="cpu")
            for seg, item in zip(refined, comparison["assignments"]):
                seg.update(item)
                seg["speaker_cluster_hint"] = item["speaker_id"]
                seg["speaker_confidence"] = None
            audio_res["diarization"] = {k:v for k,v in comparison.items() if k != "embedding_vectors"}
            merged_segments, registry = attach_reviewed_evidence(refined, visual_res, reviewed)
            # Explicit reference IDs must match the newly enrolled voices.
            clusters = []
            for anchor in reviewed["speaker_face_anchors"]:
                chunks = [original[int(a["start"]*original_sr):int(a["end"]*original_sr)] for a in anchor["audio_intervals"]]
                import numpy as np
                reference = np.concatenate(chunks, axis=0)
                name = f"ref_{anchor['speaker_id']}.wav"
                sf.write(str(work / name), reference, original_sr, subtype="PCM_16")
                clusters.append({"id":anchor["speaker_id"], "ref_wav":name,
                                 "duration_sec":len(reference)/original_sr, "reference_quality":"reviewed_source_intervals"})
            audio_res["speaker_clusters"] = clusters
            for seg in merged_segments:
                labels = [c for c in visual_res["ocr_timeline"] if c["start"] < seg["end"] and c["end"] > seg["start"]]
                seg.update({"ocr_labels":labels, "ocr_text":[c["text"] for c in labels if c.get("category") == "dialogue"]})
        else:
            refined = refine_dialogue(audio_res["segments"], audio_res["speaker_turns"], visual_res["ocr_timeline"])
            merged_segments, registry = fuse_identities(refined, visual_res["face_registry"],
                visual_res["face_timeline"], visual_res["ocr_timeline"], visual_res["visual_timeline"])
        from core.pipeline_validation import validate_timeline, validate_word_preservation, perception_review_reasons
        duration = visual_res["video_duration_sec"]
        validate_timeline(merged_segments, duration)
        integrity = validate_word_preservation(audio_res["segments"], merged_segments)
        for seg in merged_segments:
            mid = (seg["start"] + seg["end"]) / 2
            seg["visual_context"] = min(visual_res["visual_timeline"], key=lambda v: abs(v["time"] - mid), default={})
        quality = quality_report(merged_segments, registry, job.get("expected_dialogue_count"), job.get("expected_speakers"))
        if reviewed:
            quality["speaker_count_mode"] = "reviewed_reference_comparison"
            quality["speaker_count_is_independent_validation"] = False
            quality["speaker_reference_model"] = comparison["model"]
        quality["visual_enrichment_status"] = visual_res["visual_enrichment_status"]
        quality["ocr_label_count"] = len(visual_res["ocr_timeline"])
        quality["ocr_engine"] = "paddleocr"
        quality["ocr_detection_algorithm"] = "DB"
        quality["ocr_sampling_policy"] = "asr_speech_only"
        quality["ocr_sampled_frames"] = visual_res["ocr_sampling"]["sampled_frames"]
        quality["ocr_outside_speech_frames"] = visual_res["ocr_sampling"]["outside_speech_frames"]
        quality["silent_screen_labels_may_be_missed"] = True
        quality["face_count"] = len(visual_res["face_registry"])
        quality.update(integrity)
        quality["speaker_count_delta"] = len(registry) - job["expected_speakers"] if job.get("expected_speakers") is not None else None
        perception_doc = {
            "job_id": job_id,
            "created_at": utcnow_iso(),
            "language_detected": audio_res["language"],
            "duration_sec": duration,
            "segments": merged_segments,
            "speaker_clusters": audio_res["speaker_clusters"],
            "speaker_turns": audio_res["speaker_turns"],
            "diarization": audio_res["diarization"],
            "asr_segments": audio_res["segments"],
            "speaker_registry": registry,
            "face_registry": visual_res["face_registry"],
            "face_timeline": visual_res["face_timeline"],
            "quality": quality,
            "ocr_timeline": visual_res["ocr_timeline"],
            "ocr_sampling": visual_res["ocr_sampling"],
            "visual_timeline": visual_res["visual_timeline"],
            "artifacts": {
                "no_vocals": "no_vocals.wav",
                "vocals": "vocals.wav",
                "reference_wavs": [c["ref_wav"] for c in audio_res["speaker_clusters"]],
            },
        }
        if reviewed:
            perception_doc["reviewed_character_evidence"] = reviewed
        reasons = perception_review_reasons(perception_doc)
        perception_doc.update(review_required=bool(reasons), review_reasons=reasons)
        quality["review_required"] = bool(reasons)
        quality["review_reasons"] = reasons
        local_json = work / "perception_raw.json"
        local_json.write_text(json.dumps(perception_doc, ensure_ascii=False, indent=2), encoding="utf-8")

        # ---- upload artifacts to the job release ---- #
        upload_names = ["no_vocals.wav", "vocals.wav"] + perception_doc["artifacts"]["reference_wavs"] + [f["thumbnail"] for f in visual_res["face_registry"]]
        for name in upload_names:
            if checkpoint_path and (name in ("vocals.wav", "no_vocals.wav") or name.endswith(".jpg")) and gh.find_asset(tag, name):
                continue
            gh.upload_asset(tag, work / name, name=name)

        # ---- commit state and hand over to Translation phase ---- #
        script_path = settings.state_script_path(job_id, "perception_raw.json")
        gh.write_json(script_path, perception_doc, f"[pipeline] perception_raw.json for {job_id}")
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
                "dialogue_count": len(merged_segments),
                "perception_quality": quality,
                "review_required": bool(reasons),
                "review_reasons": reasons,
                "error": None,
            },
            phase=PHASE,
            status=STATUS_PERCEPTION_COMPLETED,
            message=f"Perception phase complete: {len(merged_segments)} segments, "
                    f"{len(audio_res['speaker_clusters'])} speaker clusters",
        )
        if reasons:
            gh.update_job(job_id, {"review_required":True, "review_gate":"perception_integrity", "review_reasons":reasons},
                phase=PHASE, status=STATUS_PERCEPTION_COMPLETED,
                message="Perception evidence saved; unresolved identities or segmentation block automatic voice cloning")
            tg.phase_completed(PHASE, job_id, "Evidence ready; manual review required before translation/synthesis")
            return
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
