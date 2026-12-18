"""Monotonic text-grounded subtitle boundaries, never nearest-time word cuts."""
from __future__ import annotations
from difflib import SequenceMatcher
import re
from .identity import normalized, speaker_at


def aligned_cue_spans(segments: list[dict], cues: list[dict]) -> tuple[list[dict], list[dict]]:
    words = []
    for s in segments:
        words.extend({**w, "asr_index": s["index"]} for w in (s.get("words") or [{"word": s["text"], "start": s["start"], "end": s["end"]}]) if normalized(w.get("word", "")))
    words.sort(key=lambda w: (w["start"], w["end"]))
    spans = []
    last_start = -1
    for cue in sorted(cues, key=lambda c: (c["start"], c["end"])):
        if cue.get("category") != "dialogue":
            continue
        target = normalized(cue["text"])
        if not target:
            continue
        candidates = [i for i, w in enumerate(words) if w["end"] >= cue["start"] - 1.6 and w["start"] <= cue["end"] + 0.9]
        best = None
        for a in candidates:
            if a < last_start:
                continue
            text = ""
            for b in range(a, min(len(words), a + len(target) + 3)):
                if b > a and words[b]["start"] - words[b - 1]["end"] > 1.0:
                    break
                text += normalized(words[b]["word"])
                if len(text) > len(target) * 1.5 + 2:
                    break
                similarity = SequenceMatcher(None, target, text).ratio()
                if similarity < 0.7:
                    continue
                penalty = min(3, abs(words[a]["start"] - cue["start"])) * 0.025
                length_penalty = abs(len(text) - len(target)) / max(1, len(target)) * 0.5
                score = similarity - penalty - length_penalty
                if best is None or score > best[0]:
                    best = (score, a, b + 1, similarity)
        if best:
            _, a, b, similarity = best
            spans.append({"word_start": a, "word_end": b, "label_id": cue.get("label_id"), "similarity": round(similarity, 3), "ocr_text": cue["text"]})
            last_start = a
    return words, spans


def refine_aligned(segments: list[dict], turns: list[dict], cues: list[dict]) -> list[dict]:
    words, spans = aligned_cue_spans(segments, cues)
    covered = set(i for span in spans for i in range(span["word_start"], span["word_end"]))
    boundaries = {x[k] for x in spans for k in ("word_start", "word_end")}
    groups, current = [], []
    for i, word in enumerate(words):
        if current:
            prev = current[-1]
            sid, conf = speaker_at((word["start"] + word["end"]) / 2, turns)
            pid, pconf = speaker_at((prev["start"] + prev["end"]) / 2, turns)
            pause = word["start"] - prev["end"] >= 0.38
            turn = sid and pid and sid != pid and min(conf, pconf) >= 0.65
            # ASR boundaries are a fallback outside corroborated hardsub spans.
            asr = prev["asr_index"] != word["asr_index"] and (i not in covered or i - 1 not in covered)
            sentence = bool(re.search(r"[。！？!?]$", prev["word"].strip()))
            if i in boundaries or pause or turn or asr or sentence:
                groups.append(current)
                current = []
        current.append({**word, "aligned_word_index": i})
    if current:
        groups.append(current)
    # Preserve enumerator prefixes as part of their same-ASR phrase, rather
    # than turning a lone ordinal into a fabricated dialogue cue.
    merged = []
    i = 0
    while i < len(groups):
        group = groups[i]
        if i + 1 < len(groups):
            nxt = groups[i + 1]
            token = normalized("".join(w["word"] for w in group))
            next_text = normalized("".join(w["word"] for w in nxt))
            if token in {"一", "二", "三"} and next_text.startswith(("也", "是", "则", "要")) and group[-1]["asr_index"] == nxt[0]["asr_index"] and nxt[0]["start"] - group[-1]["end"] < 0.38:
                group = group + nxt
                i += 1
        merged.append(group)
        i += 1
    out = []
    for group in merged:
        votes = {}
        for w in group:
            sid, confidence = speaker_at((w["start"] + w["end"]) / 2, turns)
            if sid:
                votes[sid] = votes.get(sid, 0) + max(0.01, w["end"] - w["start"]) * confidence
        ranked = sorted(votes, key=votes.get, reverse=True)
        sid = ranked[0] if ranked else None
        first, last = group[0]["aligned_word_index"], group[-1]["aligned_word_index"] + 1
        evidence = [s for s in spans if s["word_start"] < last and s["word_end"] > first]
        out.append({"index": len(out), "start": group[0]["start"], "end": max(group[-1]["end"], group[0]["start"] + 0.1),
                    "text": "".join(w["word"] for w in group).strip(), "words": group,
                    "source_asr_indices": sorted({w["asr_index"] for w in group}),
                    "speaker_id": sid, "speaker_cluster_hint": sid,
                    "speaker_confidence": round(votes[sid] / max(sum(votes.values()), 1e-9), 3) if sid else 0,
                    "speaker_status": "audio_clustered" if sid else "unresolved",
                    "segmentation_method": "monotonic_text_alignment", "subtitle_alignment": evidence})
    return out
