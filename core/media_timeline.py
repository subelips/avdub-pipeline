"""Read actual frame presentation times; never infer VFR timing from FPS."""
from __future__ import annotations

import json
import math
import subprocess
from bisect import bisect_left


def probe_video_timeline(video_path: str) -> dict:
    raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=best_effort_timestamp_time:stream=start_time,duration:format=duration",
        "-of", "json", str(video_path)], text=True, timeout=300)
    data = json.loads(raw)
    times = []
    for frame in data.get("frames", []):
        value = float(frame["best_effort_timestamp_time"])
        if not math.isfinite(value) or (times and value <= times[-1]):
            raise ValueError("Missing, duplicate, or non-monotonic video frame timestamps")
        times.append(value)
    if not times:
        raise ValueError("Source video has no timestamped frames")
    # Input video and extracted audio are placed on an episode-local timeline.
    # Unequal stream origins require explicit remuxing, not a guessed offset.
    origin = float((data.get("streams") or [{}])[0].get("start_time", times[0]))
    if abs(origin) > 0.001 or abs(times[0]) > 0.001:
        raise ValueError("Non-zero video origin requires timestamp normalization before localization")
    duration = float((data.get("streams") or [{}])[0].get("duration") or data.get("format", {}).get("duration", 0))
    if not math.isfinite(duration) or duration <= times[-1]:
        raise ValueError("Invalid source video duration")
    return {"frame_timestamps": times, "duration_sec": duration, "timestamp_source": "ffprobe_best_effort_pts"}


def pts_frame_plan(windows: list[dict], times: list[float], interval: float) -> list[dict]:
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("OCR interval must be finite and positive")
    if any(not math.isfinite(t) or t < 0 or (i and t <= times[i - 1]) for i, t in enumerate(times)):
        raise ValueError("Frame timestamps must be finite, nonnegative and strictly increasing")
    frames = {}
    for window_id, window in enumerate(windows):
        start, end = float(window["start"]), float(window["end"])
        if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
            raise ValueError("Invalid speech window")
        first = bisect_left(times, start)
        if first == len(times) or times[first] >= end:
            continue
        t = start + min(interval / 2, (end - start) / 2)
        while t < end:
            index = bisect_left(times, t)
            if index == len(times) or times[index] >= end:
                index = first
            frames.setdefault(index, {"frame_index": index, "time": times[index], "window_id": window_id})
            t += interval
    return [frames[k] for k in sorted(frames)]
