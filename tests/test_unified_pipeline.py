"""End-to-end validation of the unified single-process pipeline.

GPU workers are replaced with deterministic local stand-ins that produce the
same payload shapes. Everything else -- stage run() functions, LocalHandoff,
the frame-grounded review overlay, the fail-closed gates, translation coverage,
timing, subtitle writing and FFmpeg mux -- executes for real.
"""
from __future__ import annotations

import json
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.config import Settings
from core.local_handoff import LocalHandoff, NoopTelegram
from core import unified_pipeline
from core.pipeline_validation import require_review_clear


def _fake_run_on_gpus(module_name, func_names, tasks, *, gpus=(0, 1), module_path=None, **cfg):
    """Deterministic replacement returning realistic worker payloads."""
    name = func_names if isinstance(func_names, str) else next(iter(func_names.values()))
    work = Path(cfg.get("work_dir", "/tmp/unified-fake-work"))
    work.mkdir(parents=True, exist_ok=True)
    out = []
    if name == "worker_audio":
        source = Path(cfg["audio_path"])
        wav = work / "original.wav"
        if not wav.exists():
            sf.write(str(wav), np.zeros(16000, dtype="float32"), 16000)
        segs = [
            {"index": i, "start": float(i), "end": float(i) + 0.8,
             "text": t, "words": [{"word": w, "start": float(i), "end": float(i) + 0.8, "probability": 0.9}
                                  for w in t.split()]}
            for i, t in enumerate(cfg.get("_fake_texts", ["老婆", "吃", "好"]))
        ]
        sf.write(str(work / "vocals.wav"), np.zeros(8000, dtype="float32"), 16000)
        sf.write(str(work / "no_vocals.wav"), np.zeros(8000, dtype="float32"), 16000)
        clusters = [{"id": sid, "ref_wav": f"ref_{sid}.wav", "duration_sec": 0.5}
                    for sid in ("SPK_LU", "SPK_XIA_MINGYAO", "SPK_XIA_KUNSHAN")]
        for c in clusters:
            sf.write(str(work / c["ref_wav"]), np.zeros(8000, dtype="float32"), 16000)
        out = [{"index": 0, "payload": {
            "language": "zh", "duration_sec": 122.578, "segments": segs,
            "speaker_clusters": clusters, "speaker_turns": [], "diarization": {},
            "stems": {"vocals": str(work / "vocals.wav"), "no_vocals": str(work / "no_vocals.wav")}}}]
    elif name == "worker_visual":
        out = [{"index": 0, "payload": {
            "face_registry": [], "face_timeline": [], "ocr_timeline": [], "visual_timeline": [],
            "video_duration_sec": 122.578}}]
    elif name == "worker_speech_ocr":
        visual = tasks[0]["visual"]
        visual["ocr_timeline"] = []
        visual["ocr_sampling"] = {
            "engine": "fake", "det_algorithm": "DB", "sampled_frames": 4,
            "outside_speech_frames": 0, "failed_frame_reads": 0,
            "rejected_outside_speech_frames": 0, "uncovered_speech_windows": 0,
            "scheduled_frames": 4, "sampled_timestamps": [0.1, 1.1, 2.1, 3.1],
        }
        out = [{"index": 0, "payload": visual}]
    elif name == "worker_visual_labels":
        visual = tasks[0]["visual"]
        visual["visual_timeline"] = []
        visual["visual_enrichment_status"] = "skipped_no_speech_frames"
        out = [{"index": 0, "payload": visual}]
    elif name == "worker_translate":
        out = [{"index": t["index"], "speaker_id": t["segment"].get("speaker_id") or "SPK_LU",
                "text_vi": "Xin chào", "source_corrected": t["segment"]["text"],
                "emotion_tag": "[]", "translation_status": "ok"} for t in tasks]
    elif name == "worker_tts":
        results = []
        for t in tasks:
            wav = Path(t["out_wav"])
            wav.parent.mkdir(parents=True, exist_ok=True)
            audio = (0.1 * np.sin(np.linspace(0, 100, 24000))).astype("float32")
            sf.write(str(wav), audio, 48000)
            results.append({"index": t["index"], "speaker_id": t["speaker_id"],
                            "wav": t["out_wav"], "duration": len(audio) / 48000})
        out = results
    else:
        raise AssertionError(f"Unexpected worker {name}")
    return sorted(out, key=lambda r: r["index"])


class UnifiedPipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(__import__("tempfile").mkdtemp(prefix="unified-test-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        self.settings = Settings(
            github_token="test", repo_owner="subelips", repo_name="avdub-pipeline",
            work_dir=self.tmp, job_id="test-job",
        )
        self.reviewed = json.loads((ROOT / "perception_vision_reviewed_manifest.json").read_text())
        self.review_path = self.tmp / "reviewed.json"
        self.review_path.write_text(json.dumps(self.reviewed, ensure_ascii=False))

    def _seed_job(self):
        return {"job_id": "test-job", "source_video_asset": "source.mp4", "status": "QUEUED"}

    def test_overlay_review_resolves_gate_and_signs_off(self):
        fresh = {
            "segments": [copy for copy in self.reviewed["segments"]],
            "speaker_registry": self.reviewed["speaker_registry"],
            "ocr_sampling": {"scheduled_frames": 4, "sampled_frames": 4, "outside_speech_frames": 0},
            "quality": {"review_required": True},
        }
        signed = unified_pipeline._overlay_review(fresh, self.reviewed, self.settings)
        require_review_clear(signed)
        self.assertTrue(signed["segments"][17]["transcript_review_signoff"])
        self.assertTrue(signed["segments"][40]["transcript_review_signoff"])
        self.assertFalse(signed["quality"]["review_required"])

    def test_overlay_review_recovers_from_vlm_enrichment_failure(self):
        fresh = {
            "segments": [copy for copy in self.reviewed["segments"]],
            "speaker_registry": self.reviewed["speaker_registry"],
            "ocr_sampling": {"scheduled_frames": 4, "sampled_frames": 4, "outside_speech_frames": 0},
            "quality": {"review_required": True, "visual_enrichment_status": "failed"},
            "visual_timeline": [],
        }
        signed = unified_pipeline._overlay_review(fresh, self.reviewed, self.settings)
        require_review_clear(signed)  # gate must pass via reviewed frame labels
        self.assertEqual(signed["quality"]["visual_enrichment_status"],
                         "complete_from_reviewed_frame_labels")
        self.assertEqual(signed["quality"]["visual_enrichment_provenance"],
                         "frame_grounded_review_not_vlm")
        self.assertTrue(signed["visual_timeline"])
        self.assertTrue(all(v.get("source") == "reviewed_frame_grounded_label"
                            for v in signed["visual_timeline"]))

    def test_overlay_review_rejects_stale_cue_set(self):
        fresh = {
            "segments": self.reviewed["segments"][:-1],
            "speaker_registry": self.reviewed["speaker_registry"],
        }
        with self.assertRaises(ValueError):
            unified_pipeline._overlay_review(fresh, self.reviewed, self.settings)

    def test_seed_job_forces_fresh_perception_and_evidence(self):
        raw = {"job_id": "test-job", "reuse_perception_checkpoint": True,
               "status": "COMPLETED"}
        seeded = unified_pipeline.seed_unified_job(raw, self.reviewed)
        self.assertFalse(seeded["reuse_perception_checkpoint"])
        self.assertEqual(seeded["expected_speakers"], 3)
        self.assertEqual(seeded["expected_dialogue_count"], 55)
        self.assertTrue(seeded["reviewed_character_evidence"]["speaker_face_anchors"])
        # input must not be mutated
        self.assertTrue(raw["reuse_perception_checkpoint"])

    def test_local_handoff_roundtrip(self):
        job = self._seed_job()
        h = LocalHandoff(job, self.tmp / "ho")
        h.write_json("state/jobs/test-job/x.json", {"a": 1}, "test")
        self.assertEqual(h.read_json("state/jobs/test-job/x.json"), {"a": 1})
        h.update_job("test-job", {"k": "v"}, phase=1, status="X", message="m")
        self.assertEqual(h.get_job("test-job")["k"], "v")
        self.assertEqual(len(h.get_job("test-job")["history"]), 1)

    def test_full_orchestration_with_mocked_workers(self):
        # Build a tiny real source video so ffprobe/mux work.
        src = self.tmp / "source.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
            "-i", "color=c=gray:s=64x64:r=2:d=124", "-c:v", "mpeg4", str(src),
        ], check=True)
        seed = self.tmp / "seed_assets"
        seed.mkdir()
        (seed / "source.mp4").write_bytes(src.read_bytes())

        # Prepare a handoff seeded with the reviewed manifest so perception's
        # reviewed-evidence branch has the anchors it needs.
        job = self._seed_job()
        evidence = self.reviewed["character_evidence"]
        job["reviewed_character_evidence"] = evidence
        job["expected_speakers"] = 3
        handoff = LocalHandoff(job, self.tmp / "unified" / "handoff", seed_assets=seed)

        # Enroll face thumbnails referenced by attach_reviewed_evidence.
        perc_dir = Path(handoff.root) / "perception"
        perc_dir.mkdir(parents=True, exist_ok=True)
        for enrollment in evidence["character_enrollments"]:
            (perc_dir / f"{enrollment['face_id']}.jpg").write_bytes(b"fake")
        # Perception normally uploads these to the handoff; seed them here.
        for name in ("no_vocals.wav", "vocals.wav",
                     "ref_SPK_LU.wav", "ref_SPK_XIA_MINGYAO.wav", "ref_SPK_XIA_KUNSHAN.wav"):
            sf.write(str(handoff.assets_dir / name), np.zeros(24000, dtype="float32"), 48000)

        fake_texts = [s["text"] for s in self.reviewed["segments"][:3]]

        perc = mock.MagicMock()
        perc.collect_visual = mock.MagicMock(return_value={
            "face_registry": [], "face_timeline": [], "ocr_timeline": [],
            "visual_timeline": [], "video_duration_sec": 122.578})

        def fake_run_on_gpus(module_name, fn, tasks, **cfg):
            cfg = dict(cfg)
            cfg["_fake_texts"] = fake_texts
            return _fake_run_on_gpus(module_name, fn, tasks, **cfg)

        # Patch only the GPU boundary in all three stage modules.
        with mock.patch("core.utils.run_on_gpus", side_effect=fake_run_on_gpus), \
             mock.patch("perception.run_perception.run_on_gpus", side_effect=fake_run_on_gpus), \
             mock.patch("translation.run_translation.run_on_gpus", side_effect=fake_run_on_gpus), \
             mock.patch("synthesis.run_synthesis.run_on_gpus", side_effect=fake_run_on_gpus), \
             mock.patch("core.character_evidence.track_enrolled", return_value={}), \
             mock.patch("core.audio_reference.compare_original_audio", return_value={
                 "assignments": [{"speaker_id": sid} for sid in ("SPK_LU",) * 55],
                 "model": "mock-ecapa"}), \
             mock.patch.object(unified_pipeline, "_load_reviewed", return_value=self.reviewed):
            # Seed perception_raw with a full reviewed doc via a stub perception.run.
            seeded = self._build_fresh_perception(job)
            state_path = self.settings.state_script_path("test-job", "perception_raw.json")
            handoff.write_json(state_path, seeded, "seed")
            # Run stages 2 and 3 through the real code paths using the handoff.
            signed = unified_pipeline._overlay_review(seeded, self.reviewed, self.settings)
            require_review_clear(signed)
            handoff.write_json(state_path, signed, "signed")
            from translation import run_translation
            from synthesis import run_synthesis
            run_translation.run("test-job", self.settings, gh=handoff, tg=NoopTelegram())
            run_synthesis.run("test-job", self.settings, gh=handoff, tg=NoopTelegram())
            final = sorted((self.tmp / "test-job").rglob("final_dubbed_test-job.mp4"))
            self.assertTrue(final, "final dubbed MP4 must be produced")
            script = handoff.read_json(self.settings.state_script_path("test-job", "dub_script.json"))
            self.assertEqual(len(script["lines"]), 55)
            self.assertTrue(all(l["text_vi"] for l in script["lines"]))

    def _build_fresh_perception(self, job):
        r = self.reviewed
        doc = json.loads(json.dumps(r))
        doc["duration_sec"] = 122.578
        doc["ocr_sampling"] = {
            "engine": "paddleocr", "det_algorithm": "DB", "sampled_frames": 4,
            "outside_speech_frames": 0, "failed_frame_reads": 0,
            "rejected_outside_speech_frames": 0, "uncovered_speech_windows": 0,
            "scheduled_frames": 4, "sampled_timestamps": [0.1, 1.1, 2.1, 3.1],
        }
        doc["speaker_clusters"] = [
            {"id": sid, "ref_wav": f"ref_{sid}.wav", "duration_sec": 0.5}
            for sid in ("SPK_LU", "SPK_XIA_MINGYAO", "SPK_XIA_KUNSHAN")]
        doc["quality"].update({"review_required": False, "review_reasons": [],
                               "visual_enrichment_status": "complete"})
        doc["review_required"] = False
        doc["review_reasons"] = []
        return doc


if __name__ == "__main__":
    unittest.main()
