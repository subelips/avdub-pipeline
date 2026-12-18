"""Human-reviewable subtitles and honest end-to-end quality summaries."""
from __future__ import annotations


def timecode(seconds: float) -> str:
    import math
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Subtitle timestamps must be finite and nonnegative")
    ms = int(round(seconds * 1000))
    hours, rem = divmod(ms, 3600000)
    minutes, rem = divmod(rem, 60000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def write_subtitles(lines: list[dict], work) -> list:
    from .pipeline_validation import validate_timeline
    lines = sorted(lines, key=lambda row: float(row["start"]))
    if not lines:
        raise ValueError("Cannot publish empty subtitles")
    duration = max(float(line["end"]) for line in lines)
    for key in ("text_vi", "source_corrected"):
        validate_timeline(lines, duration, key)
    if any(round(line["start"] * 1000) >= round(line["end"] * 1000) for line in lines):
        raise ValueError("Subtitle cue collapses at SRT millisecond precision")
    paths = []
    for filename, key in [("subtitles_vi.srt", "text_vi"), ("subtitles_source.srt", "source_corrected")]:
        blocks = []
        for i, line in enumerate(lines, 1):
            speaker = (line.get("character_name_vi") if key == "text_vi" else line.get("character_name")) or line.get("speaker_id") or "UNKNOWN"
            blocks.append(f"{i}\n{timecode(line['start'])} --> {timecode(line['end'])}\n{speaker}: {line.get(key, '')}\n")
        p = work / filename
        p.write_text("\n".join(blocks), encoding="utf-8")
        paths.append(p)
    return paths


def synthesis_quality(script: dict, clips: list[dict], settings) -> dict:
    details = []
    for clip in clips:
        target = clip["target_duration"]
        required = clip["generated_duration"] / target
        applied = float(clip.get("applied_atempo", max(settings.atempo_min, min(settings.atempo_max, required))))
        adjusted = clip["generated_duration"] / applied
        details.append({"index": clip["index"], "borrowed_silence_seconds": clip.get("borrowed_silence_seconds", 0),
                        "speed_review_required": clip.get("speed_review_required", False), "required_atempo": round(required, 4), "applied_atempo": round(applied, 4),
                        "trimmed_seconds": round(max(0.0, adjusted - target), 3),
                        "padded_seconds": round(max(0.0, target - adjusted), 3)})
    return {"job_id": script["job_id"], "dialogue_count": len(script["lines"]), "tts_clip_count": len(clips),
            "speaker_count": len(script["speaker_registry"]), "perception": script.get("perception_quality", {}),
            "identity_preserved": script.get("quality", {}).get("identity_preserved", False),
            "translation_over_budget_lines": script.get("quality", {}).get("over_budget_lines", 0),
            "timing_review_lines": sum(d["trimmed_seconds"] > 0.15 or d["speed_review_required"] for d in details),
            "truncated_speech_lines": sum(d["trimmed_seconds"] > 0.015 for d in details),
            "speed_review_lines": sum(d["speed_review_required"] for d in details), "timing": details,
            "tts_backend": "vieneu_v3turbo_onnx_fp32", "quality_status": "requires_human_review",
            "limitations": ["Speaker count is operator-constrained, not independent verification.",
                            "Count agreement is not an accuracy metric without timestamped reference dialogue.",
                            "Unresolved character names and face links remain null rather than guessed.",
                            "Complete speech is preserved; faster-than-preferred lines require listening review. Infeasible lines block publication."]}
