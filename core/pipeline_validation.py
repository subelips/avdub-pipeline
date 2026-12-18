"""Fail-closed structural checks and explicit, stage-independent review gates.

These checks measure integrity, not ASR/translation/identity ground-truth accuracy.
"""
from __future__ import annotations

import math
from collections import Counter
from .identity import normalized


def validate_timeline(rows: list[dict], duration: float, text_key: str = "text") -> dict:
    if not math.isfinite(duration) or duration <= 0 or not rows:
        raise ValueError("A nonempty timeline and finite positive duration are required")
    by_index = {}
    previous_end = 0.0
    for row in sorted(rows, key=lambda r: float(r["start"])):
        idx = row.get("index")
        if type(idx) is not int or idx < 0 or idx in by_index:
            raise ValueError("Invalid or duplicate dialogue index")
        start, end = float(row["start"]), float(row["end"])
        if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end <= duration + 1e-6:
            raise ValueError(f"Invalid timeline for dialogue {idx}")
        if start < previous_end - 1e-6:
            raise ValueError(f"Overlapping dialogue {idx} requires review")
        text = row.get(text_key)
        if not isinstance(text, str) or not normalized(text):
            raise ValueError(f"Missing spoken text for dialogue {idx}")
        previous_end = end
        by_index[idx] = row
    return by_index


def validate_word_preservation(source: list[dict], refined: list[dict]) -> dict:
    def token(w, idx):
        return (str(w["word"]), float(w["start"]), float(w["end"]), idx)
    expected = Counter(token(w, s["index"]) for s in source
        for w in (s.get("words") or [{"word": s["text"], "start": s["start"], "end": s["end"]}])
        if normalized(w.get("word", "")))
    observed = Counter(token(w, w.get("asr_index")) for s in refined for w in s.get("words", []) if normalized(w.get("word", "")))
    if expected != observed:
        raise ValueError("Refinement lost, duplicated, or changed ASR words/timestamps")
    for row in refined:
        for word in row.get("words", []):
            start, end = float(word["start"]), float(word["end"])
            # Whisper rounds sub-3ms characters to start == end (zero-duration
            # words). Those are legitimate verbatim ASR artifacts, kept by the
            # Counter check above; accept start == end but still reject inverted
            # (start > end), non-finite, and out-of-cue intervals.
            if (not math.isfinite(start) or not math.isfinite(end)
                    or not row["start"] - 1e-6 <= start <= row["end"] + 1e-6
                    or not start <= end <= row["end"] + 1e-6):
                raise ValueError("Invalid or out-of-cue ASR word interval")
        if normalized(row["text"]) != normalized("".join(w["word"] for w in row.get("words", []))):
            raise ValueError("Refined text does not match its preserved ASR words")
    mismatches = [s["index"] for s in source if s.get("words") and
        normalized(s["text"]) != normalized("".join(w.get("word", "") for w in s["words"]))]
    return {"asr_word_count": sum(expected.values()), "asr_words_preserved": True,
            "asr_text_word_mismatch_indices": mismatches}


def perception_review_reasons(doc: dict) -> list[str]:
    reasons = []
    rows = doc.get("segments") or []
    quality = doc.get("quality") or {}
    if not rows:
        reasons.append("no_dialogue")
    if doc.get("review_required") or quality.get("review_required"):
        reasons.append("upstream_review_required")
    for key in ("dialogue_count_delta", "speaker_count_delta"):
        if quality.get(key) not in (None, 0):
            reasons.append(key)
    if quality.get("expected_speaker_count") is not None and quality.get("speaker_count") != quality["expected_speaker_count"]:
        reasons.append("speaker_count_mismatch")
    if quality.get("asr_text_word_mismatch_indices"):
        reasons.append("asr_text_word_mismatch")
    for flag, test in [
        ("unresolved_speaker", lambda s: not s.get("speaker_id")),
        ("unresolved_face", lambda s: not s.get("face_id")),
        ("unnamed_character", lambda s: not s.get("character_name")),
        ("identity_review", lambda s: s.get("identity_status") in ("unresolved", "review_required")),
        ("transcript_review", lambda s: bool(s.get("transcript_review_required"))),
        ("narration_review", lambda s: s.get("speech_role") == "narration_candidate"),
    ]:
        if any(test(s) for s in rows):
            reasons.append(flag)
    audit = doc.get("ocr_sampling") or {}
    if any(audit.get(k, 0) for k in ("outside_speech_frames", "failed_frame_reads", "rejected_outside_speech_frames", "uncovered_speech_windows")):
        reasons.append("incomplete_or_invalid_ocr_sampling")
    if audit.get("scheduled_frames", 0) != audit.get("sampled_frames", 0):
        reasons.append("ocr_frame_coverage_mismatch")
    if quality.get("visual_enrichment_status") == "failed":
        reasons.append("visual_enrichment_failed")
    registry = {r["speaker_id"]: r for r in doc.get("speaker_registry", [])}
    if len(registry) != len(doc.get("speaker_registry", [])):
        reasons.append("duplicate_speaker_registry")
    for row in rows:
        entry = registry.get(row.get("speaker_id"))
        if not entry or any(row.get(k) != entry.get(k) for k in ("face_id", "character_name")):
            reasons.append("identity_registry_mismatch")
            break
    return sorted(set(reasons))


def require_review_clear(doc: dict) -> None:
    reasons = perception_review_reasons(doc)
    if reasons:
        raise ValueError("Perception review blocks downstream execution: " + ", ".join(reasons))


def perception_fingerprint(perception: dict) -> str:
    import hashlib
    import json
    payload = json.dumps(perception, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_dub_script(script: dict, perception: dict) -> None:
    require_review_clear(perception)
    if script.get("perception_fingerprint") != perception_fingerprint(perception):
        raise ValueError("Dub script is stale or missing its upstream perception fingerprint")
    source = validate_timeline(perception["segments"], float(perception["duration_sec"]))
    lines = validate_timeline(script.get("lines") or [], float(perception["duration_sec"]), "text_vi")
    if set(source) != set(lines):
        raise ValueError("Dub script does not cover every source dialogue exactly once")
    from .translation_validation import validate_translation_coverage
    validate_translation_coverage(list(source.values()), list(lines.values()))
    if script.get("review_required") or script.get("review_reasons"):
        raise ValueError("Translation review must be cleared before synthesis")
    registry_rows = script.get("speaker_registry", [])
    registry = {r["speaker_id"]: r for r in registry_rows}
    if len(registry) != len(registry_rows):
        raise ValueError("Duplicate dub speaker registry")
    for idx, line in lines.items():
        row = source[idx]
        for key in ("speaker_id", "face_id", "character_name", "character_name_vi"):
            if line.get(key) != row.get(key):
                raise ValueError(f"Changed {key} for dialogue {idx}")
        if line.get("source_text") != row["text"] or line.get("source_corrected", row["text"]) != row["text"]:
            raise ValueError(f"Unreviewed source correction for dialogue {idx}")
        if any(abs(float(line[k]) - float(row[k])) > 1e-6 for k in ("start", "end")):
            raise ValueError(f"Changed source timeline for dialogue {idx}")
        if abs(float(line["target_duration"]) - (row["end"] - row["start"])) > 1e-6:
            raise ValueError(f"Changed target duration for dialogue {idx}")
        entry = registry.get(line["speaker_id"], {})
        if not line.get("ref_wav") or line["ref_wav"] not in entry.get("ref_wavs", []):
            raise ValueError(f"Missing or mismatched voice reference for dialogue {idx}")
        if line.get("over_budget") or line.get("source_correction_review_required"):
            raise ValueError(f"Translation requires review for dialogue {idx}")
