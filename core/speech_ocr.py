"""PaddleOCR DB detection, strictly sampled inside ASR speech timestamps.

Face tracking is deliberately separate. No speech evidence means no OCR model
initialization, no frame reads, and no fallback full-video scan.
"""
from __future__ import annotations

import math
from pathlib import Path


def _span(item: dict, duration: float) -> tuple[float, float] | None:
    try:
        start, end = float(item["start"]), float(item["end"])
    except (KeyError, TypeError, ValueError):
        return None
    if not math.isfinite(start) or not math.isfinite(end):
        return None
    start, end = max(0.0, start), min(duration, end)
    return (start, end) if start < end else None


def speech_windows(segments: list[dict], duration: float) -> list[dict]:
    """Use word spans preferentially; never bridge an ASR inter-word silence.

A nonempty word list with invalid timestamps fails closed. Segment timestamps
are only a fallback when word timestamps were not provided at all.
"""
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Video duration must be finite and positive")
    spans = []
    for position, segment in enumerate(segments):
        words = segment.get("words") or []
        items = words if words else [segment]
        for item in items:
            text = item.get("word", "") if words else segment.get("text", "")
            if not str(text).strip():
                continue
            bounds = _span(item, duration)
            if bounds:
                spans.append((*bounds, segment.get("index", position)))
    windows = []
    for start, end, index in sorted(spans, key=lambda s: (s[0], s[1])):
        if windows and start <= windows[-1]["end"]:
            windows[-1]["end"] = max(end, windows[-1]["end"])
            if index not in windows[-1]["asr_indices"]:
                windows[-1]["asr_indices"].append(index)
        else:
            windows.append({"start": start, "end": end, "asr_indices": [index]})
    return windows


def speech_frame_plan(windows: list[dict], fps: float, interval: float = 0.25) -> list[dict]:
    """Quantize onto real video frames and recheck membership after rounding."""
    if not math.isfinite(fps) or fps <= 0 or not math.isfinite(interval) or interval <= 0:
        raise ValueError("Frame rate and OCR interval must be finite and positive")
    frames = {}
    for window_id, window in enumerate(windows):
        start, end = float(window["start"]), float(window["end"])
        # Cover short utterances too, rather than sampling a whole-video grid.
        t = start + min(interval / 2, (end - start) / 2)
        while t < end:
            frame = math.ceil(t * fps - 1e-9)
            actual = frame / fps
            if start <= actual < end:
                frames.setdefault(frame, {"frame_index": frame, "time": actual,
                                          "window_id": window_id})
            elif not any(start <= f["time"] < end for f in frames.values()):
                # A midpoint may round past the end although an earlier frame fits.
                frame = math.ceil(start * fps)
                actual = frame / fps
                if start <= actual < end:
                    frames.setdefault(frame, {"frame_index": frame, "time": actual,
                                              "window_id": window_id})
            t += interval
    return [frames[k] for k in sorted(frames)]


class PaddleDBReader:
    """Small result adapter for the pinned PaddleOCR 2.9.1 API."""
    def __init__(self, *, lang: str = "ch", use_gpu: bool = True, engine=None):
        self.config = {"lang": "ch" if lang in ("ch_sim", "zh") else lang,
                       "ocr_version": "PP-OCRv4", "det_algorithm": "DB",
                       "use_angle_cls": True, "use_gpu": use_gpu,
                       "show_log": False, "enable_mkldnn": False,
                       "drop_score": 0.0}
        if engine is None:
            # PaddleOCR 2.9.1 -> imgaug uses np.sctypes, removed in numpy 2.x.
            # Restore that alias so we can keep Kaggle's self-consistent numpy 2
            # stack instead of downgrading numpy into a broken mixed install.
            from .numpy_compat import ensure_numpy1_aliases
            ensure_numpy1_aliases()
            from paddleocr import PaddleOCR
            engine = PaddleOCR(**self.config)
        self.engine = engine

    def readtext(self, image, **_compat_kwargs) -> list[tuple]:
        pages = self.engine.ocr(image, det=True, rec=True, cls=True)
        result = []
        for page in pages or []:
            for row in page or []:
                polygon, recognized = row
                text, confidence = recognized
                confidence = float(confidence)
                if math.isfinite(confidence):
                    result.append((polygon, str(text), confidence))
        return result


def collect_speech_ocr(video_path: str, work: Path, segments: list[dict], *,
                       interval: float = 0.25, lang: str = "ch", use_gpu: bool = True,
                       reader_factory=None) -> dict:
    """OCR full-frame text only at ASR-authorized video frames.

OCR cue spans describe sampled evidence, not exact overlay display durations.
Every span remains inside its speech window, and labels never bridge silence.
"""
    import cv2
    import numpy as np
    from difflib import SequenceMatcher
    from .identity import normalized
    from .vertical_ocr import recognize_vertical

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Cannot open source video for speech-gated OCR")
    try:
        from .media_timeline import probe_video_timeline, pts_frame_plan
        media = probe_video_timeline(video_path)
        times, duration = media["frame_timestamps"], media["duration_sec"]
        windows = speech_windows(segments, duration)
        plan = pts_frame_plan(windows, times, interval)
        audit = {"engine": "paddleocr", "package_version": "2.9.1",
                 "det_algorithm": "DB", "ocr_version": "PP-OCRv4",
                 "sampling_policy": "asr_speech_only", "padding_sec": 0.0,
                 "interval_sec": interval, "speech_windows": windows,
                 "scheduled_frames": len(plan), "sampled_frames": 0,
                 "sampled_timestamps": [], "outside_speech_frames": 0,
                 "failed_frame_reads": 0, "rejected_outside_speech_frames": 0,
                 "model_initialized": False, "use_gpu_requested": use_gpu,
                 "paddle_backend": "paddlepaddle",
                 "silent_screen_labels_may_be_missed": True,
                 "overlay_timestamps_are_sampled_evidence": True,
                 "timestamp_source": media["timestamp_source"],
                 "uncovered_speech_windows": len(windows) - len({p["window_id"] for p in plan})}
        if not plan:
            return {"ocr_timeline": [], "ocr_sampling": audit}
        reader = (reader_factory or PaddleDBReader)(lang=lang, use_gpu=use_gpu)
        audit["model_initialized"] = True
        cues, active, previous_window = [], {}, None
        for item in plan:
            window_id, t = item["window_id"], item["time"]
            window = windows[window_id]
            if not window["start"] <= t < window["end"]:
                raise RuntimeError("OCR frame escaped its ASR speech window")
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, item["frame_index"]):
                audit["failed_frame_reads"] += 1
                active = {}
                continue
            ok, frame = cap.read()
            if not ok:
                audit["failed_frame_reads"] += 1
                active = {}
                continue
            # Check the decoded frame too; a backend may seek approximately.
            decoded_position = cap.get(cv2.CAP_PROP_POS_FRAMES)
            decoded_index = round(decoded_position) - 1 if math.isfinite(decoded_position) else -1
            # Frame index is only used to look up its actual presentation time.
            # Unreliable/mismatching seek results fail closed, even inside speech.
            if decoded_index != item["frame_index"] or not 0 <= decoded_index < len(times):
                audit["rejected_outside_speech_frames"] += 1
                active = {}
                continue
            t = times[decoded_index]
            if not window["start"] <= t < window["end"]:
                audit["rejected_outside_speech_frames"] += 1
                active = {}
                continue
            audit["sampled_frames"] += 1
            audit["sampled_timestamps"].append(t)
            if window_id != previous_window:
                active = {}
            previous_window = window_id
            h, w = frame.shape[:2]
            scale = min(1.0, 960 / h)
            image = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))))
            results = reader.readtext(image)
            seen = set()
            for polygon, text, confidence in results:
                layout = {}
                recovered = recognize_vertical(reader, image, polygon)
                if recovered and recovered[1] > confidence:
                    text, confidence, layout = recovered
                text = str(text).strip()
                if not math.isfinite(float(confidence)) or not 0 <= confidence <= 1:
                    raise ValueError("Invalid OCR confidence")
                if confidence < 0.3 or not normalized(text):
                    continue
                poly = np.asarray(polygon, dtype=float)
                if poly.shape != (4, 2) or not np.isfinite(poly).all():
                    raise ValueError("Invalid OCR text polygon")
                oh, ow = image.shape[:2]
                bbox = [float(poly[:, 0].min() / ow), float(poly[:, 1].min() / oh),
                        float(poly[:, 0].max() / ow), float(poly[:, 1].max() / oh)]
                key = next((key for key, cue in active.items()
                            if key not in seen and cue["end"] >= t - interval * 1.5
                            and abs(cue["bbox"][0] - bbox[0]) < 0.05
                            and abs(cue["bbox"][1] - bbox[1]) < 0.05
                            and SequenceMatcher(None, normalized(cue["text"]), normalized(text)).ratio() >= 0.8), None)
                # Do not infer that a subtitle persists into the next silent interval.
                end = min(window["end"], t + interval)
                if key is None:
                    key = len(cues)
                    cue = {"label_id": f"OCR_{key + 1:04d}", "start": t, "end": end,
                           "text": text, "confidence": float(confidence), "bbox": bbox,
                           "category": "unclassified", "category_status": "pending",
                           "samples": 1, "ocr_engine": "paddleocr", "det_algorithm": "DB",
                           "speech_window_id": window_id, **layout}
                    cues.append(cue)
                    active[key] = cue
                else:
                    cue = active[key]
                    cue["end"] = end
                    cue["samples"] += 1
                    if confidence > cue["confidence"]:
                        cue.update(text=text, confidence=float(confidence), **layout)
                seen.add(key)
            active = {key: cue for key, cue in active.items() if key in seen}
        audit["uncovered_speech_windows"] = len(windows) - len({
            i for i, window in enumerate(windows)
            if any(window["start"] <= t < window["end"] for t in audit["sampled_timestamps"])})
        return {"ocr_timeline": cues, "ocr_sampling": audit}
    finally:
        cap.release()
