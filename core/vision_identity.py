"""Independent face tracking and conservative visual label interpretation.

Text detection/recognition lives in speech_ocr and requires ASR timestamps.
"""
from __future__ import annotations

import json
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from .identity import normalized
from .utils import empty_cache, logger


def collect_visual(video_path: str, work: Path, interval: float = 0.25) -> dict:
    import cv2
    import numpy as np
    import requests

    models = work / "vision_models"
    models.mkdir(parents=True, exist_ok=True)
    names = {"detector": ("face_detection_yunet", "face_detection_yunet_2023mar.onnx"),
             "recognizer": ("face_recognition_sface", "face_recognition_sface_2021dec.onnx")}
    for _, (folder, name) in names.items():
        p = models / name
        if not p.exists():
            r = requests.get(f"https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/{folder}/{name}", timeout=180)
            r.raise_for_status()
            p.write_bytes(r.content)
    detector = cv2.FaceDetectorYN.create(str(models / names["detector"][1]), "", (640, 640), 0.8, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(str(models / names["recognizer"][1]), "")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Cannot open source video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    registry, timeline = [], []
    previous = {}
    t = 0.0
    while t < duration:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        scale = min(1.0, 640 / max(h, w))
        small = cv2.resize(frame, (int(w * scale), int(h * scale)))
        detector.setInputSize((small.shape[1], small.shape[0]))
        _, detections = detector.detect(small)
        frame_faces = []
        for row in detections if detections is not None else []:
            aligned = recognizer.alignCrop(small, row)
            feature = recognizer.feature(aligned).flatten()
            feature = feature / (np.linalg.norm(feature) + 1e-9)
            scores = [float(feature @ f["embedding"]) for f in registry]
            match = int(np.argmax(scores)) if scores else -1
            new_identity = match < 0 or scores[match] < 0.48
            if new_identity:
                fid = f"FACE_{len(registry) + 1:03d}"
                thumbnail = f"{fid}.jpg"
                cv2.imwrite(str(work / thumbnail), aligned)
                registry.append({"face_id": fid, "embedding": feature, "samples": 1, "thumbnail": thumbnail, "first_seen": round(t, 3), "last_seen": round(t, 3)})
                match = len(registry) - 1
            person = registry[match]
            fid = person["face_id"]
            person["samples"] += 1
            person["last_seen"] = round(t, 3)
            # Conservative template update avoids drift from occasional bad matches.
            if not new_identity and scores[match] > 0.65:
                avg = person["embedding"] * 0.98 + feature * 0.02
                person["embedding"] = avg / (np.linalg.norm(avg) + 1e-9)
            gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY).astype("float32") / 255
            motion = 0.0
            if fid in previous and t - previous[fid][0] <= interval * 1.5:
                delta = np.abs(gray - previous[fid][1])
                # Lower central face motion minus rigid motion in upper face.
                mouth = float(delta[70:105, 25:90].mean())
                upper = float(delta[25:60, 25:90].mean())
                motion = max(0.0, mouth - upper * 0.7)
            previous[fid] = (t, gray)
            box = [float(row[0]) / small.shape[1], float(row[1]) / small.shape[0],
                   float(row[2]) / small.shape[1], float(row[3]) / small.shape[0]]
            frame_faces.append({"face_id": fid, "bbox": [round(x, 4) for x in box], "mouth_motion": round(motion, 5), "recognition_similarity": round(max(scores, default=1), 4)})
        timeline.append({"time": round(t, 3), "faces": frame_faces})
        if int(t / interval) % 40 == 0:
            logger.info("Faces %.1f/%.1fs: %d episode-local identities", t, duration, len(registry))
        t += interval
    cap.release()
    empty_cache()
    return {"face_registry": [{k: v for k, v in f.items() if k != "embedding"} for f in registry],
            "face_timeline": timeline, "ocr_timeline": [], "visual_timeline": [],
            "video_duration_sec": round(duration, 3)}


def enrich_labels(video_path: str, visual: dict, model_id: str, max_frames: int = 40, *, sample_times: list[float] | None = None) -> list[dict]:
    import cv2
    if max_frames <= 0:
        raise ValueError("max_frames must be positive")
    duration = visual["video_duration_sec"]
    cues = visual["ocr_timeline"]
    if sample_times is None:
        sample_times = sorted(set([round(i * duration / max_frames, 2) for i in range(max_frames)] +
                                  [round(c["start"] + 0.1, 2) for c in cues if c["bbox"][1] < 0.45 and c["samples"] >= 2]))
    else:
        sample_times = sorted(set(sample_times))
    if not sample_times:
        return []
    from .media_timeline import probe_video_timeline
    from bisect import bisect_left
    media = probe_video_timeline(video_path)
    pts = media["frame_timestamps"]
    authorized = visual.get("ocr_sampling", {}).get("sampled_timestamps", [])
    if not authorized or any(t not in authorized for t in sample_times):
        raise ValueError("Visual interpretation requires OCR-approved speech frame timestamps")
    # Cover the entire episode instead of keeping only the earliest frames.
    if len(sample_times) > max_frames * 2:
        last = len(sample_times) - 1
        sample_times = [sample_times[round(i * last / (max_frames * 2 - 1))] for i in range(max_frames * 2)]
    import torch
    from PIL import Image

    def _vlm_symbols():
        # transformers reorganised its lazy exports between 4.x and 5.x, and
        # some Kaggle images expose the top-level names inconsistently. Try the
        # canonical exports, then the concrete module paths.
        errors = []
        try:
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
            return AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as first:  # pragma: no cover - env-specific
            errors.append(str(first))
        try:
            from transformers.models.auto.processing_auto import AutoProcessor
            from transformers.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
            return AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as second:  # pragma: no cover - env-specific
            errors.append(str(second))
        raise ImportError("Qwen2.5-VL transformers symbols unavailable: " + " | ".join(errors))

    AutoProcessor, Qwen2_5_VLForConditionalGeneration = _vlm_symbols()
    processor = AutoProcessor.from_pretrained(model_id, min_pixels=128 * 28 * 28, max_pixels=384 * 28 * 28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.float16, device_map={"": "cuda:0"}, attn_implementation="sdpa").eval()
    cap = cv2.VideoCapture(video_path)
    out = []
    for t in sample_times:
        frame_index = bisect_left(pts, t)
        if frame_index >= len(pts) or abs(pts[frame_index] - t) > 1e-6:
            raise ValueError("Visual sample does not correspond to an actual video PTS")
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
            raise RuntimeError("Failed visual frame seek")
        ok, frame = cap.read()
        if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1 != frame_index:
            raise RuntimeError("Failed or mismatching visual frame decode")
        visible = [c for c in cues if c["start"] <= t <= c["end"]]
        prompt = ("Analyze this film frame. Return ONLY JSON with keys scene, speakers, labels. "
                  "speakers is a list of appearance descriptions (description, gender, age_range, action). "
                  "labels is a list {label_id,text,category,character_name}. Categorize these observed OCR texts ONLY as "
                  "dialogue,character_info,time,location,narration,title,watermark,unknown. "
                  "Do not invent text or names. character_name must be null unless a character introduction explicitly names the person. "
                  "Ordinary forms of address in dialogue are NOT character names. Narration means explicit narrative text, not inferred thoughts. OCR: " +
                  json.dumps([{k: c[k] for k in ("label_id", "text", "bbox")} for c in visible], ensure_ascii=False))
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=500, do_sample=False)
        raw = processor.batch_decode(generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        try:
            parsed = json.loads(raw[raw.find("{"):raw.rfind("}") + 1])
            if not isinstance(parsed, dict) or not isinstance(parsed.get("labels"), list):
                raise ValueError("Malformed visual annotation schema")
            observed = {c["label_id"]: c for c in visible}
            labels = []
            for label in parsed["labels"]:
                if not isinstance(label, dict):
                    continue
                cue = observed.get(label.get("label_id"))
                if cue and normalized(label.get("text", "")) == normalized(cue["text"]):
                    labels.append(label)
            parsed["labels"] = labels
            parsed["time"] = t
            out.append(parsed)
        except (ValueError, TypeError):
            logger.warning("Unparseable visual labels at %.2fs", t)
    cap.release()
    del model, processor
    empty_cache()
    if len(out) != len(sample_times):
        raise RuntimeError("Visual model did not return valid annotations for every selected frame")
    votes = {}
    by_id = {c["label_id"]: c for c in cues}
    allowed = {"dialogue", "character_info", "time", "location", "narration", "title", "watermark", "unknown"}
    for ann in out:
        for label in ann.get("labels", []):
            cue = by_id.get(label.get("label_id"))
            category = label.get("category")
            if cue and category in allowed and normalized(label.get("text", "")) == normalized(cue["text"]):
                votes.setdefault(cue["label_id"], []).append(category)
    for cue in cues:
        if cue["label_id"] in votes:
            ranked = Counter(votes[cue["label_id"]]).most_common()
            tied = len(ranked) > 1 and ranked[0][1] == ranked[1][1]
            cue["category"] = "unknown" if tied else ranked[0][0]
            cue["category_status"] = "review_required" if tied else "vlm_classified"
    return out


def classify_dialogue_by_asr(cues: list[dict], segments: list[dict]) -> None:
    for cue in cues:
        if cue["category"] in {"character_info", "time", "location", "narration", "title", "watermark"}:
            continue
        near = [s for s in segments if s["end"] >= cue["start"] - 0.5 and s["start"] <= cue["end"] + 0.5]
        target = normalized(cue["text"])
        matches = [SequenceMatcher(None, target, normalized(s["text"])).ratio() for s in near]
        combined = normalized("".join(s["text"] for s in near))
        if max(matches, default=0) >= 0.45 or (len(target) >= 2 and target in combined):
            cue["category"], cue["category_status"] = "dialogue", "asr_corroborated"
        elif cue["category"] == "unclassified":
            cue["category"], cue["category_status"] = "unknown", "review_required"
