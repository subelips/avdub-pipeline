"""Evidence-based dialogue segmentation and episode-local character identities.

Face IDs are anonymous within one episode, not real-person identification.
Counts supplied by an operator are benchmarks, never a reason to fabricate lines.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from typing import Any


def normalized(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", text or "", flags=re.UNICODE).lower()


def overlap(a: dict, b: dict) -> float:
    return max(0.0, min(float(a["end"]), float(b["end"])) - max(float(a["start"]), float(b["start"])))


def speaker_at(ts: float, turns: list[dict]) -> tuple[str | None, float]:
    active = [t for t in turns if float(t["start"]) <= ts <= float(t["end"])]
    if not active:
        return None, 0.0
    best = max(active, key=lambda t: float(t.get("confidence", 0)))
    return best["speaker_id"], float(best.get("confidence", 0))


def refine_dialogue(segments: list[dict], turns: list[dict], ocr: list[dict]) -> list[dict]:
    """Split at grounded OCR subtitle transitions, pauses and audio turns."""
    words = []
    for s in segments:
        source = s.get("words") or [{"word": s["text"], "start": s["start"], "end": s["end"]}]
        words.extend({**w, "asr_index": s["index"]} for w in source if str(w.get("word", "")).strip())
    words.sort(key=lambda w: (w["start"], w["end"]))
    boundaries = []
    for cue in ocr:
        if cue.get("category") != "dialogue":
            continue
        near = [w for w in words if w["end"] >= cue["start"] - 0.5 and w["start"] <= cue["end"] + 0.5]
        if not near:
            continue
        text = normalized("".join(w["word"] for w in near))
        if SequenceMatcher(None, normalized(cue["text"]), text).ratio() < 0.35:
            continue
        nearest = min(words, key=lambda w: abs(w["start"] - cue["start"]))
        if abs(nearest["start"] - cue["start"]) <= 0.7:
            boundaries.append(nearest["start"])
    groups, current = [], []
    for word in words:
        if current:
            prev = current[-1]
            sid, _ = speaker_at((word["start"] + word["end"]) / 2, turns)
            pid, _ = speaker_at((prev["start"] + prev["end"]) / 2, turns)
            cue_break = any(prev["start"] + 0.01 < b <= word["start"] + 0.01 for b in boundaries)
            turn_break = sid and pid and sid != pid
            pause_break = word["start"] - prev["end"] >= 0.38
            sentence_break = bool(re.search(r"[。！？!?]$", prev["word"].strip()))
            if (cue_break or turn_break or pause_break or sentence_break) and len(normalized("".join(w["word"] for w in current))) >= 2:
                groups.append(current)
                current = []
        current.append(word)
    if current:
        groups.append(current)
    out = []
    for group in groups:
        text = "".join(w["word"] for w in group).strip()
        start, end = float(group[0]["start"]), float(group[-1]["end"])
        votes = defaultdict(float)
        for w in group:
            sid, conf = speaker_at((w["start"] + w["end"]) / 2, turns)
            if sid:
                votes[sid] += max(0.01, w["end"] - w["start"]) * conf
        ranked = sorted(votes.items(), key=lambda kv: kv[1], reverse=True)
        sid = ranked[0][0] if ranked else None
        confidence = ranked[0][1] / max(1e-9, sum(votes.values())) if ranked else 0
        out.append({"index": len(out), "start": round(start, 3), "end": round(max(end, start + 0.1), 3),
                    "text": text, "words": group, "source_asr_indices": sorted({w["asr_index"] for w in group}),
                    "speaker_id": sid, "speaker_cluster_hint": sid,
                    "speaker_confidence": round(confidence, 3), "speaker_status": "audio_clustered" if sid else "unresolved"})
    return out


def fuse_identities(segments: list[dict], faces: list[dict], timeline: list[dict], ocr: list[dict], annotations: list[dict] | None = None) -> tuple[list[dict], list[dict]]:
    """Lock voice-to-face mappings globally; abstain on ambiguous motion evidence."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    speakers = sorted({s["speaker_id"] for s in segments if s.get("speaker_id")})
    face_ids = [f["face_id"] for f in faces]
    matrix = np.zeros((len(speakers), len(face_ids)))
    counts = Counter()
    for seg in segments:
        if not seg.get("speaker_id"):
            continue
        i = speakers.index(seg["speaker_id"])
        for frame in timeline:
            if not seg["start"] <= frame["time"] <= seg["end"]:
                continue
            dets = frame.get("faces", [])
            scores = [float(f.get("mouth_motion", 0)) for f in dets]
            for face, score in zip(dets, scores):
                if face["face_id"] not in face_ids or score < 0.025:
                    continue
                j = face_ids.index(face["face_id"])
                if len(scores) > 1 and score < max(scores) * 0.8:
                    continue
                matrix[i, j] += score
                counts[(i, j)] += 1
    locked = {}
    if matrix.size:
        rows, cols = linear_sum_assignment(-matrix)
        for i, j in zip(rows.tolist(), cols.tolist()):
            total = float(matrix[i].sum())
            share = float(matrix[i, j]) / max(total, 1e-9)
            alternatives = [float(x) for k, x in enumerate(matrix[i]) if k != j]
            margin = (float(matrix[i, j]) - max(alternatives, default=0)) / max(total, 1e-9)
            if share >= 0.65 and margin >= 0.2 and counts[(i, j)] >= 3:
                locked[speakers[i]] = {"face_id": face_ids[j], "confidence": round(share, 3), "support_frames": counts[(i, j)]}
    face_by_id = {f["face_id"]: f for f in faces}
    # Character names require explicit OCR name labels and a unique nearby face.
    names = defaultdict(list)
    for ann in annotations or []:
        for label in ann.get("labels", []):
            if label.get("category") != "character_info" or not label.get("character_name"):
                continue
            raw = str(label.get("text", ""))
            name = str(label["character_name"]).strip()
            evidence = [c for c in ocr if c["start"] - 0.6 <= ann["time"] <= c["end"] + 0.6 and normalized(name) in normalized(c["text"]) and normalized(raw) in normalized(c["text"])]
            if not evidence or not normalized(name):
                continue
            nearest = min(timeline, key=lambda f: abs(f["time"] - ann["time"]), default={})
            visible = nearest.get("faces", [])
            if len(visible) == 1:
                names[visible[0]["face_id"]].append({"name": name, "text": raw, "time": ann["time"]})
    registry = []
    for sid in speakers:
        mapping = locked.get(sid, {})
        fid = mapping.get("face_id")
        face = face_by_id.get(fid, {})
        candidates = names.get(fid, [])
        chosen = Counter(c["name"] for c in candidates).most_common(1)
        name = chosen[0][0] if chosen else None
        registry.append({"speaker_id": sid, "face_id": fid, "character_name": name,
                         "display_name": name or sid, "name_status": "ocr_evidence" if name else "unknown",
                         "name_evidence": candidates, "identity_status": "locked_motion_evidence" if fid else "unresolved",
                         "identity_confidence": mapping.get("confidence", 0), "identity_evidence": mapping,
                         "face_thumbnail": face.get("thumbnail"), "description": face.get("description", "")})
    reg = {r["speaker_id"]: r for r in registry}
    for s in segments:
        r = reg.get(s.get("speaker_id"), {})
        visible = Counter(f["face_id"] for t in timeline if s["start"] <= t["time"] <= s["end"] for f in t.get("faces", []))
        labels = [c for c in ocr if overlap(s, c) > 0]
        s.update({"face_id": r.get("face_id"), "character_name": r.get("character_name"),
                  "identity_status": r.get("identity_status", "unresolved"), "identity_confidence": r.get("identity_confidence", 0),
                  "visible_face_ids": list(visible), "ocr_labels": labels,
                  "ocr_text": [c["text"] for c in labels if c.get("category") == "dialogue"],
                  "time_labels": [c["text"] for c in labels if c.get("category") == "time"],
                  "location_labels": [c["text"] for c in labels if c.get("category") == "location"],
                  "narration_labels": [c["text"] for c in labels if c.get("category") == "narration"],
                  "speech_role": "unknown"})
    return segments, registry


def quality_report(segments: list[dict], registry: list[dict], expected_lines: int | None, expected_speakers: int | None) -> dict:
    count = len(segments)
    speakers = len(registry)
    return {"dialogue_count": count, "expected_dialogue_count": expected_lines,
            "dialogue_count_delta": count - expected_lines if expected_lines is not None else None,
            "speaker_count": speakers, "expected_speaker_count": expected_speakers,
            "speaker_count_mode": "operator_constrained" if expected_speakers else "automatic",
            "speaker_count_is_independent_validation": not bool(expected_speakers),
            "unresolved_speaker_lines": sum(not s.get("speaker_id") for s in segments),
            "unresolved_face_lines": sum(not s.get("face_id") for s in segments),
            "unnamed_lines": sum(not s.get("character_name") for s in segments),
            "review_required": (expected_lines is not None and count != expected_lines) or any(not s.get("face_id") or not s.get("speaker_id") for s in segments),
            "accuracy_status": "not_measured_without_timestamped_ground_truth",
            "warnings": ["Matching counts alone does not establish correct dialogue, speaker, or face attribution.",
                         "Face IDs are episode-local. Names are retained only with explicit OCR evidence."]}
