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
import math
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
TTS_SAMPLE_RATE = int(os.environ.get("TTS_SAMPLE_RATE", "48000"))


# =========================================================================== #
# TTS engine adapter - tolerates several VieNeu-TTS packaging variants
# =========================================================================== #
def _import_tts_class():
    from vieneu import Vieneu
    return Vieneu


def _instantiate_tts(cls, model_name: str, device: str):
    # T4 has no BF16 support; ONNX fp32 is a supported and reliable backend.
    # GPU engine may be opted into after hardware compatibility testing.
    return cls(mode="v3turbo", backend="onnx", backbone_repo=model_name)


def _add_voice(engine, speaker_id: str, ref_wav: str) -> None:
    engine.add_voice(speaker_id, ref_wav, denoise=False)
    logger.info("Cached voice %s from %s", speaker_id, Path(ref_wav).name)


def _normalise_audio(obj: Any) -> Any:
    if isinstance(obj, dict):
        for key in ("audio", "wav", "waveform", "audio_array"):
            if key in obj:
                return _normalise_audio(obj[key])
        raise ValueError(f"TTS returned dict without audio: {list(obj)[:5]}")
    return obj


def prepare_tts_waveform(audio):
    """Accept mono/stereo SDK layouts without averaging away the sample axis."""
    import numpy as np
    audio = np.asarray(audio, dtype="float32")
    if audio.ndim == 2:
        if audio.shape[1] in (1, 2) and audio.shape[0] > 2:
            audio = audio.mean(axis=1)
        elif audio.shape[0] in (1, 2) and audio.shape[1] > 2:
            audio = audio.mean(axis=0)
        else:
            raise ValueError("Ambiguous TTS channel/sample layout")
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError("Invalid TTS waveform")
    peak = float(np.max(np.abs(audio)))
    if peak <= 1e-6:
        raise ValueError("TTS returned silent audio for nonempty dialogue")
    return audio / peak * 0.92


def validate_tts_results(tasks: list[dict], results: list[dict]) -> dict:
    expected = {t["index"]: t for t in tasks}
    if len(expected) != len(tasks):
        raise ValueError("Duplicate TTS tasks")
    observed = {}
    for row in results:
        idx = row.get("index")
        if type(idx) is not int or idx not in expected or idx in observed:
            raise ValueError("Unexpected or duplicate TTS result")
        task = expected[idx]
        if row.get("speaker_id") != task["speaker_id"] or Path(row.get("wav", "")).resolve() != Path(task["out_wav"]).resolve():
            raise ValueError("TTS speaker or output path mismatch")
        info = sf.info(task["out_wav"])
        if info.frames <= 0 or not math.isfinite(info.duration) or info.duration <= 0:
            raise ValueError("Missing or empty TTS audio")
        reported = float(row.get("duration", 0))
        if not math.isfinite(reported) or abs(reported - info.duration) > 1 / info.samplerate + 1e-6:
            raise ValueError("TTS duration disagrees with actual WAV samples")
        observed[idx] = {**row, "duration": info.duration}
    if set(observed) != set(expected):
        raise ValueError("Incomplete TTS output coverage")
    return observed


# =========================================================================== #
# WORKER - cuda:0 / cuda:1 : VieNeu-TTS v3 Turbo
# =========================================================================== #
def worker_tts(chunk: List[Dict[str, Any]], **cfg: Any) -> List[Dict[str, Any]]:
    import numpy as np

    if not chunk:
        return []
    references = {}
    for task in chunk:
        if not task.get("speaker_id") or not isinstance(task.get("text_vi"), str) or not task["text_vi"].strip() or not Path(task.get("ref_wav", "")).is_file():
            raise ValueError("Each TTS task needs speech, a speaker, and its own reference file")
        sid, ref = task["speaker_id"], str(Path(task["ref_wav"]).resolve())
        if sid in references and references[sid] != ref:
            raise ValueError("Conflicting references for one speaker")
        references[sid] = ref
    cls = _import_tts_class()
    engine = _instantiate_tts(cls, cfg["tts_model"], "cuda:0")
    engine_rate = int(getattr(engine, "sample_rate", TTS_SAMPLE_RATE) or TTS_SAMPLE_RATE)
    # Every clip MUST be written at the fixed mux rate; build_filter_script
    # asserts 48 kHz with aformat and never resamples clip audio itself.
    sample_rate = TTS_SAMPLE_RATE

    # Cache every speaker embedding BEFORE the batch inference (user requirement).
    speakers = sorted({task["speaker_id"] for task in chunk if task.get("speaker_id")})
    for speaker_id in speakers:
        ref = next((t["ref_wav"] for t in chunk if t["speaker_id"] == speaker_id), None)
        if ref:
            _add_voice(engine, speaker_id, ref)

    # Current SDK takes text strings plus voice=, NOT dicts or speaker_id=.
    audios = [None] * len(chunk)
    for speaker_id in speakers:
        positions = [i for i, t in enumerate(chunk) if t["speaker_id"] == speaker_id]
        generated = engine.infer_batch([chunk[i]["text_vi"] for i in positions], voice=speaker_id)
        if len(generated) != len(positions):
            raise RuntimeError("TTS batch size mismatch")
        for i, audio in zip(positions, generated):
            audios[i] = audio
    payloads = chunk

    if isinstance(audios, dict):  # keyed by index/speaker
        audios = [audios.get(str(i), audios.get(i)) for i in range(len(payloads))]
    if len(audios) != len(payloads):
        raise RuntimeError(f"TTS returned {len(audios)} clips for {len(payloads)} lines")

    results = []
    for task, raw in zip(chunk, audios):
        audio = _normalise_audio(raw)
        if isinstance(audio, (str, os.PathLike)):
            audio, sr = sf.read(str(audio), always_2d=False)
            audio = prepare_tts_waveform(audio)
            if sr != sample_rate:
                import librosa

                audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)
        elif hasattr(audio, "cpu"):  # torch.Tensor
            audio = audio.detach().cpu().numpy()
        audio = prepare_tts_waveform(audio)
        if engine_rate != sample_rate:
            import librosa
            audio = librosa.resample(audio, orig_sr=engine_rate, target_sr=sample_rate)
            audio = prepare_tts_waveform(audio)
        out = Path(task["out_wav"])
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), audio, sample_rate, subtype="PCM_16")
        results.append(
            {
                "index": task["index"],
                "wav": str(out),
                "duration": len(audio) / sample_rate,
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
    total_duration: float | None = None,
) -> str:
    lines: List[str] = []
    for i, clip in enumerate(clips):
        target = float(clip["target_duration"])
        generated = float(clip["generated_duration"])
        start = float(clip["start"])
        if not all(math.isfinite(v) for v in (target, generated, start)) or target <= 0 or generated <= 0 or start < 0:
            raise ValueError("Invalid clip timeline")
        ratio = float(clip.get("applied_atempo", max(atempo_min, min(atempo_max, generated / target))))
        if not math.isfinite(ratio) or not 0 < ratio <= 2 or generated / ratio > target + 1e-6:
            raise ValueError(f"Dialogue {clip.get('index', i)} would lose spoken content; run complete-speech timing planning first")
        start_ms = int(round(float(clip["start"]) * 1000))
        lines.append(
            f"[{i}:a]aformat=sample_rates=48000,atempo={ratio:.12f},apad,"
            f"atrim=duration={target:.12f},asetpts=N/SR/TB,adelay={start_ms}:all=1[v{i}]"
        )
    if clips:
        mix_inputs = "".join(f"[v{i}]" for i in range(len(clips)))
        lines.append(f"{mix_inputs}amix=inputs={len(clips)}:normalize=0:duration=longest[voice_raw]")
    else:
        lines.append("anullsrc=r=48000:cl=stereo,atrim=duration=1[voice_raw]")

    if total_duration is not None:
        lines.append(f"[voice_raw]apad,atrim=duration={total_duration:.3f}[voice_full]")
        voice_label = "voice_full"
    else:
        voice_label = "voice_raw"
    lines.append(f"[{bgm_index}:a]aresample=48000,volume={bgm_volume:.3f}[bgm]")
    lines.append(f"[{voice_label}]asplit=2[voice_out][voice_key]")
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
    probe = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)], text=True)
    total_duration = float(probe.strip())
    filter_script = build_filter_script(
        clips,
        bgm_index,
        video_index,
        atempo_min=settings.atempo_min,
        atempo_max=settings.atempo_max,
        bgm_volume=settings.bgm_volume,
        total_duration=total_duration,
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
def run(job_id: str, settings: Settings, gh=None, tg=None) -> None:
    gh = gh if gh is not None else GitHubClient(settings)
    tg = tg if tg is not None else TelegramNotifier.from_settings(settings)
    tag = settings.release_tag(job_id)
    work = settings.work_dir / job_id / "synthesis"
    work.mkdir(parents=True, exist_ok=True)

    gh.update_job(
        job_id, {}, phase=PHASE, status=STATUS_SYNTHESIS_RUNNING,
        message="Synthesis phase voice cloning + mux started",
    )
    tg.phase_started(PHASE, job_id, "VieNeu-TTS v3 Turbo ONNX fp32 workers + FFmpeg ducking/mux")

    try:
        job = gh.get_job(job_id)
        script_path = settings.state_script_path(job_id, "dub_script.json")
        script = gh.read_json(script_path)
        if not script:
            raise FileNotFoundError(f"Missing upstream script {script_path}")

        from core.pipeline_validation import validate_dub_script
        perception = gh.read_json(settings.state_script_path(job_id, "perception_raw.json"))
        if not perception:
            raise ValueError("Synthesis requires the upstream perception evidence")
        validate_dub_script(script, perception)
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
        if set(resolved) != set(refs):
            raise FileNotFoundError(f"Missing speaker reference assets: {sorted(set(refs) - set(resolved))}")

        tts_tasks = []
        for line in script.get("lines", []):
            text = (line.get("text_vi") or "").strip()
            if not text:
                raise ValueError(f"Empty translation for dialogue {line['index']}; cannot skip speech")
            ref = resolved.get(line.get("ref_wav", ""))
            if ref is None:
                raise ValueError(f"Missing voice reference for {line.get('speaker_id')}; refusing another speaker fallback")
            tts_tasks.append(
                {
                    "index": int(line["index"]),
                    "text_vi": text,
                    "speaker_id": line["speaker_id"],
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
        by_index = validate_tts_results(tts_tasks, tts_results)

        clips: List[Dict[str, Any]] = []
        lines_by_index = {line["index"]: line for line in script["lines"]}
        for task in tts_tasks:
            line = lines_by_index[task["index"]]
            res = by_index.get(task["index"])
            if not res or not Path(res["wav"]).is_file():
                raise RuntimeError(f"No TTS audio for dialogue {task['index']}")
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

        from core.timing import plan_complete_speech
        source_duration = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)], text=True).strip())
        clips = plan_complete_speech(clips, source_duration, preferred_min=settings.atempo_min, preferred_max=settings.atempo_max)
        by_clip = {c["index"]: c for c in clips}
        for line in script["lines"]:
            if line["index"] in by_clip:
                line["source_end"] = line["end"]
                line["end"] = round(line["start"] + by_clip[line["index"]]["target_duration"], 5)
        from core.deliverables import write_subtitles, synthesis_quality
        subtitles = write_subtitles(script["lines"], work)
        validation = synthesis_quality(script, clips, settings)
        gh.write_json(settings.state_script_path(job_id, "validation.json"), validation, f"synthesis validation for {job_id}")
        for subtitle in subtitles:
            gh.upload_asset(tag, subtitle, name=subtitle.name)
        gh.write_json(settings.state_script_path(job_id, "dub_script_timed.json"), script, f"Complete-speech timeline for {job_id}")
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
                "validation": validation,
                "scripts": {"validation": settings.state_script_path(job_id, "validation.json")},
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
