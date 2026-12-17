#!/usr/bin/env python3
"""PHASE 2 - Context-Aware Diarization & Localization.

Inputs : perception_raw.json (pipeline-state) + release artifacts metadata.
GPUs   : two Qwen-VL 4B workers, one per T4 (even indices -> cuda:0, odd -> cuda:1).

Responsibilities
  1. Build a GLOBAL speaker registry by reconciling Phase-1 audio clusters with
     the visual descriptions produced by Qwen-VL, so a speaker keeps the same
     ID for the entire episode.
  2. Correct ASR errors against OCR hardsub evidence.
  3. Translate to natural Vietnamese with correct xưng hô, emotion tags and an
     isochronous character budget (<= 220 chars and ~duration * chars/sec).

Output : state/jobs/<job>/dub_script.json + repository_dispatch translation.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import (
    DONE_EVENTS,
    FAILURE_EVENT,
    STATUS_FAILED,
    STATUS_TRANSLATION_COMPLETED,
    STATUS_TRANSLATION_RUNNING,
    Settings,
)
from core.github_sync import GitHubClient
from core.telegram_notifier import TelegramNotifier
from core.utils import empty_cache, logger, run_on_gpus, utcnow_iso

PHASE = 2


def _parse_json_loose(text: str) -> Any:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def _truncate_words(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return (cut or text[:limit]).rstrip(" ,.;:") + "…"


# =========================================================================== #
# Global speaker registry (parent, CPU only)
# =========================================================================== #
def build_speaker_registry(perception: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Reconcile audio clusters with visual descriptions into canonical IDs."""
    clusters = perception.get("speaker_clusters") or []
    segments = perception.get("segments") or []
    if not clusters:
        return []

    by_cluster: Dict[str, List[str]] = {c["id"]: [] for c in clusters}
    meta_by_cluster: Dict[str, Dict[str, str]] = {c["id"]: {} for c in clusters}
    for seg in segments:
        cid = seg.get("speaker_cluster_hint") or "S0"
        if cid not in by_cluster:
            by_cluster[cid] = []
            meta_by_cluster[cid] = {}
        visual = seg.get("visual_context") or {}
        for sp in visual.get("speakers", [])[:2]:
            desc = " ".join(
                str(sp.get(k, "")) for k in ("description", "gender", "age_range", "action")
            ).strip()
            if desc:
                by_cluster[cid].append(desc)
                for key in ("gender", "age_range", "emotion"):
                    if sp.get(key) and key not in meta_by_cluster[cid]:
                        meta_by_cluster[cid][key] = str(sp[key])

    descriptions = [" ".join(dict.fromkeys(by_cluster[c["id"]])) or f"speaker {c['id']}" for c in clusters]
    aliases = [c["id"] for c in clusters]

    # Near-duplicate visual profiles are merged into one on-screen identity.
    labels = list(range(len(clusters)))
    if len(clusters) > 1:
        try:
            from sklearn.cluster import AgglomerativeClustering
            from sklearn.feature_extraction.text import TfidfVectorizer

            matrix = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1).fit_transform(
                descriptions
            )
            labels = AgglomerativeClustering(
                n_clusters=None, distance_threshold=0.82, metric="cosine", linkage="average"
            ).fit_predict(matrix.toarray()).tolist()
        except Exception as exc:  # pragma: no cover - degrade gracefully
            logger.warning("Speaker profile clustering unavailable (%s); keeping audio clusters", exc)

    grouped: Dict[int, List[int]] = {}
    for idx, lab in enumerate(labels):
        grouped.setdefault(int(lab), []).append(idx)

    registry: List[Dict[str, Any]] = []
    for n, indices in enumerate(sorted(grouped.values(), key=lambda g: min(g)), start=1):
        alias_list = [aliases[i] for i in indices]
        merged_meta: Dict[str, str] = {}
        for i in indices:
            for k, v in meta_by_cluster[aliases[i]].items():
                merged_meta.setdefault(k, v)
        registry.append(
            {
                "speaker_id": f"SPK_{n:02d}",
                "aliases": alias_list,
                "ref_wavs": [
                    c["ref_wav"] for c in clusters if c["id"] in alias_list and c.get("ref_wav")
                ],
                "profile": {
                    "description": " / ".join(dict.fromkeys(descriptions[i] for i in indices))[:500],
                    "gender": merged_meta.get("gender", "unknown"),
                    "age_range": merged_meta.get("age_range", "adult"),
                    "emotion_bias": merged_meta.get("emotion", "neutral"),
                },
                "segment_count": sum(
                    1 for s in segments if s.get("speaker_cluster_hint") in alias_list
                ),
            }
        )
    return registry


def map_hint_to_speaker(hint: str, registry: List[Dict[str, Any]]) -> str:
    for entry in registry:
        if hint in entry["aliases"]:
            return entry["speaker_id"]
    return registry[0]["speaker_id"] if registry else "SPK_01"


# =========================================================================== #
# WORKER - cuda:0 / cuda:1 : Qwen-VL 4B correction + localization
# =========================================================================== #
def worker_translate(chunk: List[Dict[str, Any]], **cfg: Any) -> List[Dict[str, Any]]:
    import torch
    from transformers import AutoModelForVision2Seq, AutoProcessor

    logger.info("Loading Qwen-VL %s on assigned T4", cfg["vlm_model"])
    processor = AutoProcessor.from_pretrained(
        cfg["vlm_model"], min_pixels=256 * 28 * 28, max_pixels=512 * 28 * 28
    )
    model = AutoModelForVision2Seq.from_pretrained(
        cfg["vlm_model"],
        torch_dtype=torch.float16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    ).eval()

    registry = cfg["registry"]
    registry_text = "\n".join(
        f"- {e['speaker_id']} (aliases {','.join(e['aliases'])}): "
        f"{e['profile']['gender']}, {e['profile']['age_range']}, "
        f"{e['profile']['description'][:180]}"
        for e in registry
    )
    system_prompt = (
        "You are a professional film dubbing translator working into VIETNAMESE.\n"
        f"Canonical speaker registry (use ONLY these IDs):\n{registry_text}\n\n"
        "For every dialogue line:\n"
        "1. Fix obvious ASR mistakes using the OCR hint when it agrees with context; "
        "otherwise keep the ASR text.\n"
        "2. Assign the speaker_id that best matches the visual description. "
        "Keep the same ID for the same person across the episode.\n"
        "3. Translate to natural spoken Vietnamese with correct xưng hô "
        "(anh/chị/em/ông/bà/con cháu) inferred from age and gender of speaker and listener.\n"
        "4. Add ONE fitting emotion tag from: [cười], [thở dài], [giận dữ], [buồn], "
        "[ngạc nhiên], [sợ hãi], [thì thầm], [gấp gáp], or [] if neutral. "
        "Place the tag at the start of text_vi.\n"
        "5. Respect the character budget strictly: text_vi must be <= max_chars characters "
        "(including the tag). Shorter is fine; keep the meaning.\n"
        "6. Return ONLY a JSON array, one object per input line, same index, with keys: "
        "index, speaker_id, text_vi, source_corrected, emotion_tag.\n"
    )

    results: List[Dict[str, Any]] = []
    for pos, task in enumerate(chunk):
        seg = task["segment"]
        duration = max(0.5, float(seg["end"]) - float(seg["start"]))
        max_chars = min(
            int(cfg["max_chars_per_line"]),
            max(24, int(duration * float(cfg["chars_per_second"]))),
        )
        visual = seg.get("visual_context") or {}
        ocr = seg.get("ocr_text") or []
        prev = chunk[pos - 1]["segment"].get("index") if pos > 0 else None
        user_prompt = (
            f"LINE index={seg['index']} | timecode {seg['start']:.2f}-{seg['end']:.2f}s "
            f"(duration {duration:.2f}s)\n"
            f"ASR: {seg.get('text','')}\n"
            f"OCR hint: {' / '.join(ocr) if ocr else '(none)'}\n"
            f"Scene: {visual.get('scene','(unknown)')}\n"
            f"On-screen people: {json.dumps(visual.get('speakers', []), ensure_ascii=False)[:600]}\n"
            f"Phase-1 speaker hint: {seg.get('speaker_cluster_hint','S0')}\n"
            f"Previous line index: {prev}\n"
            f"max_chars = {max_chars}\n"
            "Return the JSON array now."
        )
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": [{"type": "text", "text": user_prompt}]},
        ]
        try:
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=None, videos=None, padding=True, return_tensors="pt").to(
                "cuda:0"
            )
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=min(320, max_chars + 120), do_sample=False)
            raw = processor.batch_decode(
                generated[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )[0]
            parsed = _parse_json_loose(raw)
            item = None
            if isinstance(parsed, list):
                item = next((x for x in parsed if isinstance(x, dict) and x.get("index") == seg["index"]), None)
            if item is None and isinstance(parsed, dict):
                item = parsed
            if item is None:
                raise ValueError(f"Unparseable model output: {raw[:200]!r}")

            text_vi = str(item.get("text_vi") or seg.get("text") or "").strip()
            if len(text_vi) > max_chars:
                # One strict retry, then word-boundary truncation as a hard guarantee.
                fix_prompt = (
                    f"Rewrite this Vietnamese line to at most {max_chars} characters, "
                    f"keeping meaning and the leading emotion tag. Return ONLY the line.\n{text_vi}"
                )
                fix_messages = [{"role": "user", "content": [{"type": "text", "text": fix_prompt}]}]
                fix_text = processor.apply_chat_template(fix_messages, tokenize=False, add_generation_prompt=True)
                fix_inputs = processor(text=[fix_text], return_tensors="pt").to("cuda:0")
                with torch.inference_mode():
                    fix_out = model.generate(**fix_inputs, max_new_tokens=max_chars + 40, do_sample=False)
                text_vi = processor.batch_decode(
                    fix_out[:, fix_inputs["input_ids"].shape[1] :], skip_special_tokens=True
                )[0].strip()
            text_vi = _truncate_words(text_vi, max_chars)

            tag_match = re.match(r"^(\[[^]]+\])\s*", text_vi)
            emotion_tag = str(item.get("emotion_tag") or "").strip()
            if tag_match and not emotion_tag:
                emotion_tag = tag_match.group(1)
                if len(text_vi) > max_chars:
                    text_vi = _truncate_words(text_vi[len(emotion_tag) :].strip(), max_chars)
                    text_vi = f"{emotion_tag} {text_vi}"
            results.append(
                {
                    "index": seg["index"],
                    "speaker_id": str(item.get("speaker_id") or map_hint_to_speaker(
                        seg.get("speaker_cluster_hint", "S0"), registry
                    )),
                    "text_vi": text_vi[:max_chars],
                    "source_corrected": str(item.get("source_corrected") or seg.get("text") or "")[:500],
                    "emotion_tag": emotion_tag[:24],
                    "max_chars": max_chars,
                }
            )
        except Exception as exc:  # noqa: BLE001 - keep the pipeline moving
            logger.warning("Translation failed for line %s: %s; using deterministic fallback", seg["index"], exc)
            fallback = _truncate_words(str(seg.get("text") or "").strip(), max_chars)
            results.append(
                {
                    "index": seg["index"],
                    "speaker_id": map_hint_to_speaker(seg.get("speaker_cluster_hint", "S0"), registry),
                    "text_vi": fallback[:max_chars],
                    "source_corrected": str(seg.get("text") or ""),
                    "emotion_tag": "[]",
                    "max_chars": max_chars,
                }
            )

    del model, processor
    empty_cache()
    return results


# =========================================================================== #
# Orchestration
# =========================================================================== #
def run(job_id: str, settings: Settings) -> None:
    gh = GitHubClient(settings)
    tg = TelegramNotifier.from_settings(settings)
    work = settings.work_dir / job_id / "translation"
    work.mkdir(parents=True, exist_ok=True)

    gh.update_job(
        job_id, {}, phase=PHASE, status=STATUS_TRANSLATION_RUNNING,
        message="Translation phase diarization + localization started",
    )
    tg.phase_started(PHASE, job_id, "Qwen-VL 4B on both T4s | isochronous VI translation")

    try:
        perception_path = settings.state_script_path(job_id, "perception_raw.json")
        perception = gh.read_json(perception_path)
        if not perception:
            raise FileNotFoundError(f"Missing upstream script {perception_path}")

        registry = build_speaker_registry(perception)
        segments = perception.get("segments") or []
        logger.info("Built registry: %s", [e["speaker_id"] for e in registry])

        # Phase-2 tasks are the segments themselves; round-robin splits even/odd.
        tasks = [
            {"index": i, "segment": seg} for i, seg in enumerate(segments)
        ]
        if tasks:
            translated = run_on_gpus(
                __name__,
                "worker_translate",
                tasks,
                gpus=settings.gpus[:2],
                timeout=int(os.environ.get("TRANSLATION_TIMEOUT_SEC", "10800")),
                module_path=str(Path(__file__).resolve()),
                registry=registry,
                vlm_model=settings.vlm_model,
                max_chars_per_line=settings.max_chars_per_line,
                chars_per_second=settings.chars_per_second,
            )
            lines_by_index = {item["index"]: item for item in translated}
        else:
            lines_by_index = {}

        ref_by_speaker: Dict[str, str] = {}
        for entry in registry:
            if entry["ref_wavs"]:
                ref_by_speaker[entry["speaker_id"]] = entry["ref_wavs"][0]

        dub_lines: List[Dict[str, Any]] = []
        for seg in segments:
            idx = seg["index"]
            t = lines_by_index.get(idx, {})
            speaker = t.get("speaker_id") or map_hint_to_speaker(
                seg.get("speaker_cluster_hint", "S0"), registry
            )
            start, end = float(seg["start"]), float(seg["end"])
            dub_lines.append(
                {
                    "index": idx,
                    "speaker_id": speaker,
                    "ref_wav": ref_by_speaker.get(speaker, ""),
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "target_duration": round(end - start, 3),
                    "text_vi": t.get("text_vi") or str(seg.get("text") or "")[: settings.max_chars_per_line],
                    "source_corrected": t.get("source_corrected") or seg.get("text", ""),
                    "emotion_tag": t.get("emotion_tag") or "[]",
                }
            )

        script = {
            "job_id": job_id,
            "created_at": utcnow_iso(),
            "target_language": "vi",
            "speaker_registry": registry,
            "lines": dub_lines,
            "quality": {
                "lines": len(dub_lines),
                "avg_chars": round(
                    sum(len(x["text_vi"]) for x in dub_lines) / max(1, len(dub_lines)), 1
                ),
                "max_chars_observed": max((len(x["text_vi"]) for x in dub_lines), default=0),
                "limit": settings.max_chars_per_line,
            },
        }
        (work / "dub_script.json").write_text(
            json.dumps(script, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        script_path = settings.state_script_path(job_id, "dub_script.json")
        gh.write_json(script_path, script, f"[dubflow] dub_script.json for {job_id}")
        gh.update_job(
            job_id,
            {
                "scripts": {"dub_script": script_path},
                "speaker_registry": registry,
                "dub_line_count": len(dub_lines),
            },
            phase=PHASE,
            status=STATUS_TRANSLATION_COMPLETED,
            message=f"Translation phase complete: {len(dub_lines)} lines, {len(registry)} speakers",
        )
        gh.send_dispatch(
            DONE_EVENTS[PHASE],
            {
                "job_id": job_id,
                "next_phase": 3,
                "script": script_path,
                "release_tag": settings.release_tag(job_id),
                "line_count": len(dub_lines),
            },
        )
        tg.phase_completed(
            PHASE, job_id,
            f"{len(dub_lines)} lines | {len(registry)} speakers | "
            f"max {script['quality']['max_chars_observed']} chars",
        )
    except Exception as exc:  # noqa: BLE001
        try:
            gh.update_job(
                job_id, {"error": f"{type(exc).__name__}: {exc}"},
                phase=PHASE, status=STATUS_FAILED, message="Translation phase failed",
            )
            gh.send_dispatch(FAILURE_EVENT, {"job_id": job_id, "phase": PHASE, "error": str(exc)[:500]})
        except Exception as state_exc:  # pragma: no cover
            logger.error("Failed to persist failure state: %s", state_exc)
        tg.phase_failed(PHASE, job_id, exc)
        raise
    finally:
        empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", default=os.environ.get("JOB_ID"))
    args, _unknown = parser.parse_known_args()  # ignore Jupyter/papermill injected argv
    settings = Settings.from_env(phase=PHASE)
    if args.job_id:
        settings.job_id = args.job_id
    run(settings.require_job_id(), settings)


if __name__ == "__main__":
    main()
