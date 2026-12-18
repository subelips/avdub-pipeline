"""Chinese OCR, anonymous persistent face IDs, and conservative visual labels."""
from __future__ import annotations

import json
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from .identity import normalized
from .utils import empty_cache, logger


def collect_visual(video_path: str, work: Path, interval: float = 0.25) -> dict:
    import cv2
    import easyocr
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
    reader = easyocr.Reader(["ch_sim", "en"], gpu=True, verbose=False)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Cannot open source video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    registry, timeline, cues, active = [], [], [], {}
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
        # OCR full frame includes side titles/name cards, not just dialogue crop.
        # Resize to 720 high to keep Chinese legible without 1080x1920 cost.
        ocr_frame = cv2.resize(frame, (int(w * min(1, 960 / h)), min(h, 960)))
        results = reader.readtext(ocr_frame, detail=1, paragraph=False, batch_size=8)
        seen = set()
        for polygon, text, confidence in results:
            layout_info = {}
            from .vertical_ocr import recognize_vertical
            recovered = recognize_vertical(reader, ocr_frame, polygon)
            if recovered and recovered[1] > confidence:
                text, confidence, layout_info = recovered
            text = str(text).strip()
            if confidence < 0.3 or len(normalized(text)) < 2:
                continue
            poly = np.asarray(polygon, dtype=float)
            ow, oh = ocr_frame.shape[1], ocr_frame.shape[0]
            bbox = [float(poly[:, 0].min() / ow), float(poly[:, 1].min() / oh), float(poly[:, 0].max() / ow), float(poly[:, 1].max() / oh)]
            key = None
            for existing, item in active.items():
                if item["end"] >= t - interval * 1.5 and abs(item["bbox"][1] - bbox[1]) < 0.05 and SequenceMatcher(None, normalized(item["text"]), normalized(text)).ratio() >= 0.8:
                    key = existing
                    break
            if key is None:
                key = len(cues)
                cue = {"label_id": f"OCR_{key + 1:04d}", "start": round(t, 3), "end": round(min(t + interval, duration), 3),
                       "text": text, "confidence": round(float(confidence), 3), "bbox": [round(x, 4) for x in bbox],
                       "category": "unclassified", "category_status": "pending", "samples": 1, **layout_info}
                cues.append(cue)
                active[key] = cue
            else:
                cue = active[key]
                cue["end"] = round(min(t + interval, duration), 3)
                cue["samples"] += 1
                if confidence > cue["confidence"]:
                    cue["text"], cue["confidence"] = text, round(float(confidence), 3)
            seen.add(key)
        active = {k: v for k, v in active.items() if k in seen}
        if int(t / interval) % 40 == 0:
            logger.info("Visual %.1f/%.1fs: %d face identities, %d OCR cues", t, duration, len(registry), len(cues))
        t += interval
    cap.release()
    del reader
    empty_cache()
    return {"face_registry": [{k: v for k, v in f.items() if k != "embedding"} for f in registry],
            "face_timeline": timeline, "ocr_timeline": cues, "video_duration_sec": round(duration, 3)}


def enrich_labels(video_path: str, visual: dict, model_id: str, max_frames: int = 40) -> list[dict]:
    import cv2
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_id, min_pixels=128 * 28 * 28, max_pixels=384 * 28 * 28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.float16, device_map={"": "cuda:0"}, attn_implementation="sdpa").eval()
    cap = cv2.VideoCapture(video_path)
    duration = visual["video_duration_sec"]
    cues = visual["ocr_timeline"]
    sample_times = sorted(set([round(i * duration / max_frames, 2) for i in range(max_frames)] +
                              [round(c["start"] + 0.1, 2) for c in cues if c["bbox"][1] < 0.45 and c["samples"] >= 2]))
    sample_times = sample_times[:max_frames * 2]
    out = []
    for t in sample_times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            continue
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
            parsed["time"] = t
            out.append(parsed)
        except (ValueError, TypeError):
            logger.warning("Unparseable visual labels at %.2fs", t)
    cap.release()
    del model, processor
    empty_cache()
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
            cue["category"] = Counter(votes[cue["label_id"]]).most_common(1)[0][0]
            cue["category_status"] = "vlm_classified"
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
