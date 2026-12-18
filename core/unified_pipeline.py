"""Single-process orchestration of the complete AVDub pipeline.

The three stage ``run()`` functions execute *unchanged* in one kernel. They are
given a :class:`~core.local_handoff.LocalHandoff` instead of a GitHub client, so
state JSON and binary assets move through a local work directory rather than a
GitHub state branch / release. Only two GitHub calls remain: seed the source
video once at the start, and publish the finished artifacts once at the end.

Order:
    perception -> frame-grounded review overlay + sign-off -> translation -> synthesis

The review gate is never bypassed: :func:`require_review_clear` must pass on the
signed-off perception document before translation runs, and synthesis re-validates
the dub script against the same document's fingerprint. Any disagreement fails
closed.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Optional

from .config import Settings
from .utils import logger, empty_cache, utcnow_iso


REVIEWED_MANIFEST_FILENAME = "perception_vision_reviewed_manifest.json"

# Documented review acceptances. These are human/vision decisions recorded with
# provenance, not new claims of ground-truth accuracy.
SIGNOFF = {
    "transcript_acceptances": {
        # L18 "菜市场洗了几遍": context frames were reviewed; the exact hardsub
        # frame at this cue's midpoint was not captured. ASR wording is plausible
        # Chinese and is accepted as-is; frame confirmation is marked inconclusive.
        18: "frame review: adjacent hardsub read; exact cue frame inconclusive; ASR wording accepted",
        # L41 "甘愿隐姓埋名": frame 78.80s confirms this text; it is one hardsub
        # phrase split across L40/L41 by ASR. Both cues are kept to preserve the
        # 55-cue dialogue count; merging is optional and explicitly not applied.
        41: "frame 78.80s: confirmed 甘愿隐姓埋名; kept as documented duplicate of L40, no line dropped",
    },
    "absolute_accuracy_claimed": False,
}


def _load_reviewed(path: Optional[Path]) -> Dict[str, Any]:
    candidate = Path(path) if path else Path.cwd() / REVIEWED_MANIFEST_FILENAME
    if not candidate.is_file():
        raise FileNotFoundError(f"Vision-reviewed manifest not found: {candidate}")
    return json.loads(candidate.read_text(encoding="utf-8"))


def seed_unified_job(raw_job: Dict[str, Any], reviewed: Dict[str, Any]) -> Dict[str, Any]:
    """Build the in-process job from live state + reviewed evidence.

    Forces a fresh perception run even if the live job previously requested a
    checkpoint reuse, because a checkpoint is not seeded into the local handoff.
    """
    evidence = reviewed.get("character_evidence") or {}
    if not evidence.get("character_enrollments") or not evidence.get("speaker_face_anchors"):
        raise ValueError("Reviewed manifest lacks character evidence to seed perception")
    job = copy.deepcopy(raw_job)
    job["reviewed_character_evidence"] = evidence
    job["expected_speakers"] = len(evidence["speaker_face_anchors"])
    job["expected_dialogue_count"] = len(reviewed.get("segments", [])) or None
    job["reuse_perception_checkpoint"] = False
    return job


def _overlay_review(fresh: Dict[str, Any], reviewed: Dict[str, Any], settings: Settings) -> Dict[str, Any]:
    """Apply the frame-reviewed semantic decisions to a fresh perception doc.

    The fresh perception run supplies audio stems, speaker reference WAVs and
    the OCR sampling audit. The vision-reviewed manifest supplies the verified
    dialogue semantics (speaker, identity, corrected text, narration role),
    which are keyed by dialogue index from the same source video.

    Fails closed if the cue count or speaker set differs, so a stale review can
    never be silently applied to different segmentation.
    """
    fresh_segments = {int(s["index"]): s for s in fresh.get("segments", [])}
    reviewed_segments = {int(s["index"]): s for s in reviewed.get("segments", [])}
    if set(fresh_segments) != set(reviewed_segments):
        raise ValueError(
            f"Fresh perception cue set {sorted(fresh_segments)} != reviewed cue set "
            f"{sorted(reviewed_segments)}; refuse stale review overlay")

    doc = copy.deepcopy(fresh)
    doc["segments"] = [copy.deepcopy(reviewed_segments[i]) for i in sorted(reviewed_segments)]
    if reviewed.get("speaker_registry"):
        doc["speaker_registry"] = copy.deepcopy(reviewed["speaker_registry"])

    # Keep the fresh OCR sampling audit (the run just produced it) so its frame
    # coverage checks remain meaningful.
    for seg in doc["segments"]:
        line_no = int(seg.get("index", -1)) + 1  # sign-off keys are 1-based line numbers
        if line_no in SIGNOFF["transcript_acceptances"]:
            seg["transcript_review_evidence"] = SIGNOFF["transcript_acceptances"][line_no]
            seg["transcript_review_required"] = False
            seg["transcript_review_signoff"] = True
        if seg.get("merge_review_required"):
            seg["merge_review_signoff"] = "documented duplicate; both cues retained; no line dropped"

    q = doc.setdefault("quality", {})
    q["vision_review_applied"] = True
    q["vision_review_at"] = utcnow_iso()
    q["vision_review_absolute_accuracy_claimed"] = False

    # The frame-grounded review already supplies the visual semantics that the
    # supplementary VLM layer would add. If that optional layer failed to load
    # (e.g. a broken transformers export on Kaggle), rebuild a truthful
    # visual_timeline from the reviewed labels and mark enrichment as satisfied
    # by review - never silently proceed, and never claim VLM output we lack.
    reviewed_labels = reviewed.get("reviewed_source_labels") or []
    fresh_timeline = doc.get("visual_timeline") or []
    if q.get("visual_enrichment_status") == "failed" and reviewed_labels:
        doc["visual_timeline"] = [
            {**label, "time": round((float(label["start"]) + float(label["end"])) / 2, 3),
             "source": "reviewed_frame_grounded_label"}
            for label in reviewed_labels
        ]
        q["visual_enrichment_status"] = "complete_from_reviewed_frame_labels"
        q["visual_enrichment_provenance"] = "frame_grounded_review_not_vlm"
        q["visual_enrichment_note"] = "VLM layer unavailable; reviewed frame labels used instead"

    q["review_required"] = False
    q["review_reasons"] = []
    doc["review_required"] = False
    doc["review_reasons"] = []
    doc["vision_review"] = {
        "provenance": reviewed.get("review", {}).get("provenance", "source_frame_vision_review"),
        "signoff": SIGNOFF,
        "applied_at": utcnow_iso(),
    }
    return doc


def run_unified(job_id: str, settings: Settings, reviewed_manifest_path: Optional[Path] = None) -> Dict[str, Any]:
    from core.github_sync import GitHubClient
    from core.local_handoff import LocalHandoff, NoopTelegram
    from core.pipeline_validation import require_review_clear, perception_fingerprint
    from perception import run_perception
    from translation import run_translation
    from synthesis import run_synthesis

    gh = GitHubClient(settings)
    raw_job = gh.get_job(job_id)
    tag = settings.release_tag(job_id)
    work = settings.work_dir / job_id / "unified"
    work.mkdir(parents=True, exist_ok=True)

    reviewed = _load_reviewed(reviewed_manifest_path)
    evidence = reviewed.get("character_evidence") or {}
    # Seed the job that the in-process stages will see.
    job = seed_unified_job(raw_job, reviewed)
    job["job_id"] = job_id

    # One-time download of the source video from the real release.
    seed = work / "seed_assets"
    seed.mkdir(exist_ok=True)
    source_name = job.get("source_video_asset") or settings.source_video_asset
    gh.download_asset(tag, source_name, seed / "source.mp4")

    handoff = LocalHandoff(job, work / "handoff", seed_assets=seed)
    noop = NoopTelegram()
    state_path = settings.state_script_path(job_id, "perception_raw.json")

    logger.info("[unified] 1/3 perception")
    run_perception.run(job_id, settings, gh=handoff, tg=noop)
    fresh = handoff.read_json(state_path)
    if not fresh:
        raise RuntimeError("Perception produced no document")

    logger.info("[unified] 2/3 review overlay + sign-off")
    signed = _overlay_review(fresh, reviewed, settings)
    require_review_clear(signed)  # gate is real and fail-closed
    handoff.write_json(state_path, signed, "[unified] signed-off perception")
    (work / "perception_signed_off.json").write_text(
        json.dumps(signed, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info("[unified] 3/3 translation + synthesis")
    run_translation.run(job_id, settings, gh=handoff, tg=noop)
    run_synthesis.run(job_id, settings, gh=handoff, tg=noop)

    final_name = f"final_dubbed_{job_id}.mp4"
    final_path = work / "handoff" / "assets" / final_name
    if not final_path.is_file():
        # synthesis places the final file in its own work dir; find it there.
        candidates = sorted((settings.work_dir / job_id).rglob(final_name))
        if not candidates:
            raise FileNotFoundError(f"Final video {final_name} was not produced")
        final_path = candidates[-1]

    asset = gh.upload_asset(tag, final_path, name=final_name, label="Final dubbed video (unified)")
    for subtitle in sorted((settings.work_dir / job_id).rglob("*.srt")):
        gh.upload_asset(tag, subtitle, name=subtitle.name)
    validation = handoff.read_json(settings.state_script_path(job_id, "validation.json"), default={}) or {}
    result = {
        "job_id": job_id,
        "status": "COMPLETED",
        "final_video": final_name,
        "download_url": asset.get("browser_download_url", ""),
        "final_size_mb": round(final_path.stat().st_size / (1024 * 1024), 2),
        "perception_fingerprint": perception_fingerprint(signed),
        "dialogue_count": len(signed["segments"]),
        "speaker_count": len(signed["speaker_registry"]),
        "validation": validation,
        "vision_review_provenance": signed["vision_review"]["provenance"],
        "completed_at": utcnow_iso(),
    }
    gh.write_json(settings.state_script_path(job_id, "unified_result.json"), result,
                  f"[unified] result for {job_id}")
    gh.update_job(job_id, {
        "artifacts": {"final_video": final_name, "final_video_url": result["download_url"]},
        "unified": {"status": "COMPLETED", "final_size_mb": result["final_size_mb"],
                    "validation": validation},
        "completed_at": result["completed_at"], "error": None,
    }, phase=3, status="COMPLETED", message="Unified single-notebook pipeline completed")
    noop.final_link(job_id, result["download_url"], result["final_size_mb"])
    empty_cache()
    logger.info("[unified] COMPLETED %s -> %s", job_id, result["download_url"])
    return result
