"""Fit complete speech into real timeline slots; never cut spoken content."""
from __future__ import annotations


class TimingFitError(ValueError):
    pass


def plan_complete_speech(clips: list[dict], video_duration: float, *, preferred_min: float = 0.85, preferred_max: float = 1.25, hard_max: float = 2.0, guard: float = 0.02) -> list[dict]:
    if video_duration <= 0 or not 0 < preferred_min <= preferred_max <= hard_max <= 2.0:
        raise ValueError('Invalid timeline or speed bounds')
    ordered = sorted(clips, key=lambda c: (float(c['start']), c['index']))
    result = []
    for i, c in enumerate(ordered):
        start = float(c['start'])
        original = max(0.1, float(c['target_duration']))
        generated = float(c['generated_duration'])
        if generated <= 0 or start < 0 or start >= video_duration:
            raise TimingFitError(f"Invalid audio duration or start for dialogue {c['index']}")
        next_start = float(ordered[i + 1]['start']) if i + 1 < len(ordered) else video_duration
        available = min(video_duration, next_start) - start
        if available <= 0:
            raise TimingFitError(f"Overlapping starts for dialogue {c['index']}")
        # No artificial gap is inserted when source dialogue is continuous.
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
            if adjusted > target + 0.005:
                ratio = generated / target
                if ratio > hard_max:
                    raise TimingFitError(f"Dialogue {c['index']} needs speed {ratio:.2f}; shorten or regenerate its translation instead of truncating speech")
        result.append({**c, 'source_target_duration': original, 'target_duration': round(target, 5),
                       'applied_atempo': round(ratio, 7), 'borrowed_silence_seconds': round(borrowed, 4),
                       'speed_review_required': ratio > preferred_max + 0.001,
                       'timing_policy': 'complete_audio_no_truncation'})
    return result
