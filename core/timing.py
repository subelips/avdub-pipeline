"""Fit complete speech into real timeline slots; never cut spoken content."""
from __future__ import annotations

import math


class TimingFitError(ValueError):
    pass


def plan_complete_speech(clips: list[dict], video_duration: float, *, preferred_min: float = 0.85, preferred_max: float = 1.25, hard_max: float = 2.0, guard: float = 0.02) -> list[dict]:
    if not all(math.isfinite(x) for x in (video_duration, preferred_min, preferred_max, hard_max, guard)) or video_duration <= 0 or guard < 0 or not 0 < preferred_min <= preferred_max <= hard_max <= 2.0:
        raise ValueError("Invalid timeline or speed bounds")
    ids = [c.get("index") for c in clips]
    if any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
        raise TimingFitError("Invalid or duplicate clip indexes")
    ordered = sorted(clips, key=lambda c: (float(c["start"]), c["index"]))
    result = []
    for i, c in enumerate(ordered):
        start, original, generated = (float(c[k]) for k in ("start", "target_duration", "generated_duration"))
        if not all(math.isfinite(x) for x in (start, original, generated)) or generated <= 0 or original <= 0 or start < 0 or start >= video_duration or start + original > video_duration + 1e-6:
            raise TimingFitError(f"Invalid audio duration or source interval for dialogue {c['index']}")
        next_start = float(ordered[i + 1]["start"]) if i + 1 < len(ordered) else video_duration
        if not math.isfinite(next_start) or next_start < start + original - 1e-6:
            raise TimingFitError(f"Overlapping source intervals for dialogue {c['index']}")
        available = min(video_duration, next_start) - start
        if available <= 0:
            raise TimingFitError(f"Overlapping starts for dialogue {c['index']}")
        if available > original + guard:
            available -= guard
        target = min(original, available)
        ratio = max(preferred_min, min(preferred_max, generated / target))
        adjusted = generated / ratio
        borrowed = 0.0
        if adjusted > target:
            extended = min(available, adjusted)
            borrowed = max(0.0, extended - target)
            target = extended
            if adjusted > target:
                ratio = generated / target
                if ratio > hard_max + 1e-9:
                    raise TimingFitError(f"Dialogue {c['index']} needs speed {ratio:.2f}; shorten or regenerate its translation instead of truncating speech")
        # Keep full precision; serialization/FFmpeg quantization must not shorten speech.
        result.append({**c, "source_target_duration": original, "target_duration": target,
                       "applied_atempo": ratio, "borrowed_silence_seconds": borrowed,
                       "speed_review_required": ratio > preferred_max + 1e-9,
                       "timing_policy": "complete_audio_no_truncation"})
    return result
