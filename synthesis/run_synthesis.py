#!/usr/bin/env python3
"""PHASE 3 - Neural Voice Cloning & Video Muxing.

  * Downloads no_vocals.wav, ref_speaker_X.wav and dub_script.json.
  * Two VieNeu-TTS v3 Turbo processes: even line indices -> cuda:0, odd -> cuda:1.
    Each process calls add_voice(speaker_id, ref_wav) once per speaker to cache
    the embedding, then runs infer_batch() for speed.
  * FFmpeg (multithreaded CPU) applies atempo in [0.85, 1.25], pads/trims to the
    exact timecode, ducks the BGM with sidechaincompress and muxes the final MP4.

Output: Release asset final_dubbed_<job_id>.mp4, status COMPLETED, Telegram link.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import soundfile as sf

from core.config import (
    DONE_EVENTS,
    FAILURE_EVENT,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_SYNTHESIS_RUNNING,
    Settings,
)
from core.github_sync import GitHubClient
from core.telegram_notifier import TelegramNotifier
from core.utils import empty_cache, logger, run_on_gpus, utcnow_iso

PHASE = 3
FFMPEG_THREADS = int(os.environ.get("FFMPEG_THREADS", "8"))
TTS_SAMPLE_RATE = int(os.environ.get("TTS_SAMPLE_RATE", "24000"))


# =========================================================================== #
# TTS engine adapter - tolerates several VieNeu-TTS packaging variants
# =========================================================================== #
def _import_tts_class():
    candidates = (
        ("vienu", "VieNeuTTS"),
        ("vienu_tts", "VieNeuTTS"),
        ("vienu_tts_v3", "VieNeuTTS"),
        ("vienu_tts", "VieNeuTTSv3"),
    )
    errors = []
    for mod_name, cls_name in candidates:
        try:
            module = importlib.import_module(mod_name)
            return getattr(module, cls_name)
        except (ImportError, AttributeError) as exc:
            errors.append(f"{mod_name}.{cls_name}: {exc}")
    raise RuntimeError(
        "VieNeu-TTS v3 Turbo package not importable. Install the vendor wheel in the "
        "kernel (see README). Tried:\n" + "\n".join(errors)
    )


def _instantiate_tts(cls, model_name: str, device: str):
    attempts = (
        lambda: cls.from_pretrained(model_name, device=device),
        lambda: cls(model_name=model_name, device=device),
        lambda: cls(model=model_name, device=device),
        lambda: cls(model_name, device=device),
        lambda: cls(device=device),
    )
    first_error = None
    for make in attempts:
        try:
            return make()
        except TypeError as exc:
            first_error = exc
    raise RuntimeError(f"Cannot initialise VieNeu-TTS with model {model_name}: {first_error}")


def _add_voice(engine, speaker_id: str, ref_wav: str) -> None:
    for name in ("add_voice", "add_speaker", "register_speaker"):
        method = getattr(engine, name, None)
        if method is None:
            continue
        for call in (
            lambda: method(speaker_id, ref_wav),
            lambda: method(speaker_id=speaker_id, ref_wav_path=ref_wav),
            lambda: method(speaker_id=speaker_id, ref_wav=ref_wav),
        ):
            try:
                call()
                logger.info("[TTS] cached voice %s from %s via %s()", speaker_id, Path(ref_wav).name, name)
                return
            except TypeError:
                continue
    raise RuntimeError("VieNeu-TTS engine exposes no add_voice(speaker_id, ref_wav) compatible API")


def _normalise_audio(obj: Any) -> Any:
    if isinstance(obj, dict):
        for key in ("audio", "wav", "waveform", "audio_array"):
            if key in obj:
                return _normalise_audio(obj[key])
        raise ValueError(f"TTS returned dict without audio: {list(obj)[:5]}")
    return obj


# =========================================================================== #
# WORKER - cuda:0 / cuda:1 : VieNeu-TTS v3 Turbo
# =========================================================================== #
def worker_tts(chunk: List[Dict[str, Any]], **cfg: Any) -> List[Dict[str, Any]]:
    import numpy as np

    cls = _import_tts_class()
    engine = _instantiate_tts(cls, cfg["tts_model"], "cuda:0")
    sample_rate = int(getattr(engine, "sample_rate", TTS_SAMPLE_RATE) or TTS_SAMPLE_RATE)

    # Cache every speaker embedding BEFORE the batch inference (user requirement).
    speakers = sorted({task["speaker_id"] for task in chunk if task.get("speaker_id")})
    for speaker_id in speakers:
        ref = next((t["ref_wav"] for t in chunk if t["speaker_id"] == speaker_id), None)
        if ref:
            _add_voice(engine, speaker_id, ref)

    payloads = [{"text": t["text_vi"], "speaker_id": t["speaker_id"]} for t in chunk]
    audios: List[Any]
    infer_batch = getattr(engine, "infer_batch", None)
    if infer_batch:
        try:
            audios = infer_batch(payloads)
        except TypeError:
            audios = infer_batch(
                [p["text"] for p in payloads],
                speaker_ids=[p["speaker_id"] for p in payloads],
            )
    else:
        infer = getattr(engine, "infer", None)
        if infer is None:
            raise RuntimeError("VieNeu-TTS exposes neither infer_batch() nor infer()")
        audios = [infer(p["text"], speaker_id=p["speaker_id"]) for p in payloads]

    if isinstance(audios, dict):  # keyed by index/speaker
        audios = [audios.get(str(i), audios.get(i)) for i in range(len(payloads))]
    if len(audios) != len(payloads):
        raise RuntimeError(f"TTS returned {len(audios)} clips for {len(payloads)} lines")

    results = []
    for task, raw in zip(chunk, audios):
        audio = _normalise_audio(raw)
        if isinstance(audio, (str, os.PathLike)):
            audio, sr = sf.read(str(audio), always_2d=False)
            if sr != sample_rate:
                import librosa

                audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)
        elif hasattr(audio, "cpu"):  # torch.Tensor
            audio = audio.detach().cpu().numpy()
        audio = np.asarray(audio, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=-1)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1e-6:
            audio = audio / peak * 0.92
        out = Path(task["out_wav"])
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), audio, sample_rate, subtype="PCM_16")
        results.append(
            {
                "index": task["index"],
                "wav": str(out),
                "duration": round(len(audio) / sample_rate, 4),
                "speaker_id": task["speaker_id"],
            }
        )

    del engine
    empty_cache()
    return results


# =========================================================================== #
# FFmpeg assembly (parent, CPU)
# =========================================================================== #
def build_filter_script(
    clips: List[Dict[str, Any]],
    bgm_index: int,
    video_index: int,
    *,
    atempo_min: float,
    atempo_max: float,
    bgm_volume: float,
) -> str:
    lines: List[str] = []
    for i, clip in enumerate(clips):
        target = max(0.2, float(clip["target_duration"]))
        generated = max(0.05, float(clip["generated_duration"]))
        ratio = target / generated
        ratio = max(atempo_min, min(atempo_max, ratio))
        start_ms = int(round(float(clip["start"]) * 1000))
        lines.append(
            f"[{i}:a]aresample=48000,atempo={ratio:.5f},apad,"
            f"atrim=duration={target:.3f},asetpts=N/SR/TB,adelay={start_ms}:all=1[v{i}]"
        )
    if clips:
        mix_inputs = "".join(f"[v{i}]" for i in range(len(clips)))
        lines.append(f"{mix_inputs}amix=inputs={len(clips)}:normalize=0:duration=longest[voice_raw]")
    else:
        lines.append("anullsrc=r=48000:cl=stereo,atrim=duration=1[voice_raw]")

    lines.append(f"[{bgm_index}:a]aresample=48000,volume={bgm_volume:.3f}[bgm]")
    lines.append("[voice_raw]asplit=2[voice_out][voice_key]")
    lines.append(
        "[bgm][voice_key]sidechaincompress=threshold=0.02:ratio=8:attack=20:release=400:makeup=1[ducked]"
    )
    lines.append(
        "[ducked][voice_out]amix=inputs=2:normalize=0:duration=longest,"
        "loudnorm=I=-16:TP=-1.5:LRA=11[aout]"
    )
    return ";\n".join(lines) + "\n"


def mux_video(
    clips: List[Dict[str, Any]],
    bgm_path: Path,
    video_path: Path,
    output: Path,
    settings: Settings,
) -> Path:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required on PATH")
    bgm_index = len(clips)
    video_index = bgm_index + 1
    filter_script = build_filter_script(
        clips,
        bgm_index,
        video_index,
        atempo_min=settings.atempo_min,
        atempo_max=settings.atempo_max,
        bgm_volume=settings.bgm_volume,
    )
    script_path = output.parent / "ffmpeg_filter.txt"
    script_path.write_text(filter_script, encoding="utf-8")

    cmd: List[str] = [
        "ffmpeg", "-y", "-loglevel", "warning",
        "-threads", str(FFMPEG_THREADS),
        "-filter_threads", str(FFMPEG_THREADS),
    ]
    for clip in clips:
        cmd += ["-i", clip["wav"]]
    cmd += ["-i", str(bgm_path), "-i", str(video_path)]
    cmd += [
        "-filter_complex_script", str(script_path),
        "-map", f"{video_index}:v:0",
        "-map", "[aout]",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart",
        "-shortest",
        str(output),
    ]
    logger.info("Muxing %d voice clips into %s", len(clips), output.name)
    subprocess.run(cmd, check=True, timeout=int(os.environ.get("MUX_TIMEOUT_SEC", "7200")))
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("FFmpeg produced an empty output file")
    return output


# =========================================================================== #
# Orchestration
# =========================================================================== #
def run(job_id: str, settings: Settings) -> None:
    gh = GitHubClient(settings)
    tg = TelegramNotifier.from_settings(settings)
    tag = settings.release_tag(job_id)
    work = settings.work_dir / job_id / "synthesis"
    work.mkdir(parents=True, exist_ok=True)

    gh.update_job(
        job_id, {}, phase=PHASE, status=STATUS_SYNTHESIS_RUNNING,
        message="Synthesis phase voice cloning + mux started",
    )
    tg.phase_started(PHASE, job_id, "2x VieNeu-TTS v3 Turbo + FFmpeg ducking/mux")

    try:
        job = gh.get_job(job_id)
        script_path = settings.state_script_path(job_id, "dub_script.json")
        script = gh.read_json(script_path)
        if not script:
            raise FileNotFoundError(f"Missing upstream script {script_path}")

        video_asset = job.get("source_video_asset") or settings.source_video_asset
        video_path = gh.download_asset(tag, video_asset, work / "source.mp4")
        bgm_path = gh.download_asset(tag, "no_vocals.wav", work / "no_vocals.wav")

        # Resolve reference WAVs with a deterministic fallback.
        refs = sorted({line.get("ref_wav") for line in script.get("lines", []) if line.get("ref_wav")})
        available = [a["name"] for a in gh.list_assets(gh.ensure_release(tag))]
        resolved: Dict[str, Path] = {}
        for name in refs:
            if name in available:
                resolved[name] = gh.download_asset(tag, name, work / name)
        fallback = next(iter(resolved.values()), None)
        if fallback is None:
            raise FileNotFoundError(f"No ref_speaker_*.wav found in release {tag}")

        tts_tasks = []
        for line in script.get("lines", []):
            text = (line.get("text_vi") or "").strip()
            if not text:
                continue
            ref = resolved.get(line.get("ref_wav", ""), fallback)
            tts_tasks.append(
                {
                    "index": int(line["index"]),
                    "text_vi": text[: settings.max_chars_per_line],
                    "speaker_id": line.get("speaker_id") or "SPK_01",
                    "ref_wav": str(ref),
                    "out_wav": str(work / "tts" / f"line_{int(line['index']):04d}.wav"),
                }
            )

        tts_results = []
        if tts_tasks:
            tts_results = run_on_gpus(
                __name__,
                "worker_tts",
                tts_tasks,
                gpus=settings.gpus[:2],
                timeout=int(os.environ.get("SYNTHESIS_TTS_TIMEOUT_SEC", "10800")),
                module_path=str(Path(__file__).resolve()),
                tts_model=settings.tts_model,
            )
        by_index = {item["index"]: item for item in tts_results}

        clips: List[Dict[str, Any]] = []
        for task, line in zip(tts_tasks, (l for l in script["lines"] if (l.get("text_vi") or "").strip())):
            res = by_index.get(task["index"])
            if not res or not Path(res["wav"]).is_file():
                logger.warning("No TTS audio for line %s - skipping", task["index"])
                continue
            generated = res["duration"] or sf.info(res["wav"]).duration
            clips.append(
                {
                    "index": task["index"],
                    "wav": res["wav"],
                    "start": float(line["start"]),
                    "target_duration": float(line["target_duration"]),
                    "generated_duration": generated,
                }
            )
        clips.sort(key=lambda c: c["index"])

        final_name = f"final_dubbed_{job_id}.mp4"
        final_path = mux_video(clips, bgm_path, video_path, work / final_name, settings)

        asset = gh.upload_asset(tag, final_path, name=final_name, label=f"Final dubbed video {job_id}")
        download_url = asset["browser_download_url"]
        size_mb = final_path.stat().st_size / (1024 * 1024)
        gh.update_job(
            job_id,
            {
                "artifacts": {"final_video": final_name, "final_video_url": download_url},
                "final_size_mb": round(size_mb, 2),
                "completed_at": utcnow_iso(),
            },
            phase=PHASE,
            status=STATUS_COMPLETED,
            message=f"Final MP4 published ({size_mb:.1f} MB)",
        )
        gh.send_dispatch(
            DONE_EVENTS[PHASE],
            {"job_id": job_id, "phase": 3, "status": STATUS_COMPLETED, "asset": final_name},
        )
        tg.final_link(job_id, download_url, size_mb)
        logger.info("Pipeline COMPLETED for %s: %s", job_id, download_url)
    except Exception as exc:  # noqa: BLE001
        try:
            gh.update_job(
                job_id, {"error": f"{type(exc).__name__}: {exc}"},
                phase=PHASE, status=STATUS_FAILED, message="Synthesis phase failed",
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
