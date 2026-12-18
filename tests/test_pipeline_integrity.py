"""Integrity checks must fail before model loading or publishing bad results."""
import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from core.media_timeline import pts_frame_plan, probe_video_timeline
from core.pipeline_validation import (validate_timeline, validate_word_preservation,
    perception_review_reasons, require_review_clear, validate_dub_script, perception_fingerprint)
from core.translation_validation import validate_translation_coverage
from core.timing import plan_complete_speech
from core.deliverables import write_subtitles, timecode, synthesis_quality
from core.identity import speaker_at
from core.dialogue_alignment import refine_aligned
from synthesis.run_synthesis import prepare_tts_waveform, validate_tts_results, build_filter_script, worker_tts


class PipelineIntegrityTests(unittest.TestCase):
    def fixture(self):
        row = {"index": 0, "start": 0.2, "end": 1.0, "text": "你好",
               "speaker_id": "S1", "face_id": "F1", "character_name": "夏明瑶",
               "character_name_vi": "Hạ Minh Dao"}
        doc = {"duration_sec": 2, "segments": [row], "speaker_registry": [
            {"speaker_id": "S1", "face_id": "F1", "character_name": "夏明瑶"}], "quality": {}}
        line = {**row, "source_text": row["text"], "source_corrected": row["text"],
                "text_vi": "Xin chào", "target_duration": .8, "ref_wav": "S1.wav"}
        script = {"lines": [line], "perception_fingerprint": perception_fingerprint(doc),
                  "speaker_registry": [{"speaker_id": "S1", "ref_wavs": ["S1.wav"]}]}
        return doc, script

    def test_valid_source_and_script_pass(self):
        doc, script = self.fixture()
        validate_dub_script(script, doc)

    def test_invalid_or_empty_timeline_fails(self):
        for rows in ([], [{"index": 0, "start": 0, "end": math.nan, "text": "话"}],
                     [{"index": True, "start": 0, "end": 1, "text": "话"}],
                     [{"index": 0, "start": 0, "end": 1, "text": " "}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                validate_timeline(rows, 2)

    def test_duplicate_or_overlapping_dialogue_is_rejected(self):
        a = {"index": 0, "start": 0, "end": 1, "text": "话"}
        for b in ({**a}, {**a, "index": 1, "start": .5, "end": 1.5}):
            with self.assertRaises(ValueError):
                validate_timeline([a, b], 2)

    def test_lost_duplicate_or_changed_word_is_rejected(self):
        source = [{"index": 0, "start": 0, "end": .5, "text": "你", "words": [{"word": "你", "start": 0, "end": .5}]}]
        lines = refine_aligned(source, [], [])
        self.assertTrue(validate_word_preservation(source, lines)["asr_words_preserved"])
        for bad in ([], lines + lines, [{**lines[0], "text": "好"}]):
            with self.assertRaises(ValueError):
                validate_word_preservation(source, bad)

    def test_zero_duration_whisper_word_is_preserved_and_accepted(self):
        # Whisper rounds sub-3ms chars to start == end; the reviewed manifest
        # has such words. They are legitimate and must not fail the gate, while
        # inverted/non-finite/out-of-cue intervals still must.
        source = [{"index": 0, "start": 78.7, "end": 78.8, "text": "氏买", "words": [
            {"word": "氏", "start": 78.74, "end": 78.74},
            {"word": "买", "start": 78.74, "end": 78.74}]}]
        lines = refine_aligned(source, [], [])
        audit = validate_word_preservation(source, lines)
        self.assertTrue(audit["asr_words_preserved"])
        # Inverted interval must still be rejected.
        bad = copy.deepcopy(lines)
        bad[0]["words"][0]["end"] = bad[0]["words"][0]["start"] - 0.01
        with self.assertRaises(ValueError):
            validate_word_preservation(source, bad)

    def test_asr_text_word_disagreement_is_a_review_flag(self):
        source = [{"index": 0, "text": "你好", "start": 0, "end": .5, "words": [{"word": "你", "start": 0, "end": .5}]}]
        audit = validate_word_preservation(source, refine_aligned(source, [], []))
        self.assertEqual(audit["asr_text_word_mismatch_indices"], [0])

    def test_short_word_cue_is_not_artificially_extended(self):
        source = [{"index": 0, "text": "一二", "start": 0, "end": .12, "words": [
            {"word": "一", "start": 0, "end": .04}, {"word": "二", "start": .06, "end": .12}]}]
        lines = refine_aligned(source, [], [{"category": "dialogue", "start": .06, "end": .12, "text": "二"}])
        self.assertEqual(lines[0]["end"], .04)
        validate_timeline(lines, 1)

    def test_overlapping_speakers_abstain(self):
        self.assertEqual(speaker_at(.5, [{"start": 0, "end": 1, "speaker_id": "A", "confidence": .99},
            {"start": 0, "end": 1, "speaker_id": "B", "confidence": .8}]), (None, 0))

    def test_review_flags_cannot_be_bypassed_by_stage(self):
        for key, value in (("speaker_id", None), ("face_id", None), ("character_name", None),
                           ("transcript_review_required", True), ("speech_role", "narration_candidate")):
            doc, _ = self.fixture()
            doc["segments"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                require_review_clear(doc)

    def test_count_and_ocr_failures_require_review(self):
        for quality, audit in [({"speaker_count": 2, "expected_speaker_count": 3}, {}),
                               ({"dialogue_count_delta": -1}, {}),
                               ({}, {"scheduled_frames": 3, "sampled_frames": 2}),
                               ({}, {"uncovered_speech_windows": 1}),
                               ({"visual_enrichment_status": "failed"}, {})]:
            doc, _ = self.fixture()
            doc.update(quality=quality, ocr_sampling=audit)
            self.assertTrue(perception_review_reasons(doc))

    def test_registry_conflicts_require_review(self):
        doc, _ = self.fixture()
        doc["speaker_registry"][0]["face_id"] = "F2"
        self.assertIn("identity_registry_mismatch", perception_review_reasons(doc))

    def test_synthesis_rejects_missing_changed_or_stale_lines(self):
        for change in (lambda s: s.update(lines=[]),
                       lambda s: s["lines"].append(copy.deepcopy(s["lines"][0])),
                       lambda s: s["lines"][0].update(speaker_id="S2"),
                       lambda s: s["lines"][0].update(face_id="F2"),
                       lambda s: s["lines"][0].update(text_vi=""),
                       lambda s: s["lines"][0].update(ref_wav="S2.wav"),
                       lambda s: s["lines"][0].update(start=.3),
                       lambda s: s["lines"][0].update(source_corrected="请走开"),
                       lambda s: s["lines"][0].update(over_budget=True),
                       lambda s: s.update(perception_fingerprint="old")):
            doc, script = self.fixture()
            change(script)
            with self.assertRaises(ValueError):
                validate_dub_script(script, doc)

    def test_translation_rejects_nontext_markup_and_source_leakage(self):
        source = [{"index": 0, "speaker_id": "S", "text": "Hello"}]
        for value in (123, [], {}, "...", "Hello", "𠀀", "かな", '{"text": "Xin chào"}'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_translation_coverage(source, [{"index": 0, "speaker_id": "S", "text_vi": value}])

    def test_nan_negative_and_duplicate_timing_fail(self):
        base = {"index": 0, "start": 0, "target_duration": .1, "generated_duration": .12}
        for key in ("start", "target_duration", "generated_duration"):
            with self.assertRaises(ValueError):
                plan_complete_speech([{**base, key: math.nan}], 1)
        for duration in (math.inf, math.nan, -1):
            with self.assertRaises(ValueError):
                plan_complete_speech([base], duration)
        with self.assertRaises(ValueError):
            plan_complete_speech([base, base], 1)
        with self.assertRaises(ValueError):
            plan_complete_speech([{**base, "target_duration": -1}], 1)

    def test_small_clips_keep_true_slot_in_filter_and_report(self):
        clips = plan_complete_speech([{"index": 0, "start": 0, "target_duration": .04, "generated_duration": .05},
                                     {"index": 1, "start": .04, "target_duration": .04, "generated_duration": .05}], .1)
        text = build_filter_script(clips, 2, 3, atempo_min=.85, atempo_max=1.25, bgm_volume=.4)
        self.assertIn("atrim=duration=0.040000000000", text)
        settings = Mock(atempo_min=.85, atempo_max=1.25)
        report = synthesis_quality({"job_id": "test", "lines": [{}, {}], "speaker_registry": []}, clips, settings)
        self.assertEqual(report["truncated_speech_lines"], 0)

    def test_tts_channel_layouts_preserve_samples_and_silence_fails(self):
        mono = np.sin(np.arange(100) / 10)
        for array in (mono, mono[None, :], mono[:, None], np.stack([mono, mono]), np.stack([mono, mono], axis=1)):
            self.assertEqual(len(prepare_tts_waveform(array)), 100)
        for array in (np.zeros(100), np.array([np.nan]), np.ones((3, 100)), None):
            with self.assertRaises(ValueError):
                prepare_tts_waveform(array)

    def test_missing_reference_or_speaker_fails_before_tts_model_load(self):
        for task in ({"index": 0, "speaker_id": None, "text_vi": "Xin chào", "ref_wav": "missing.wav"},
                     {"index": 0, "speaker_id": "S", "text_vi": "", "ref_wav": "missing.wav"}):
            with patch("synthesis.run_synthesis._import_tts_class") as model:
                with self.assertRaises(ValueError):
                    worker_tts([task], tts_model="unused")
                model.assert_not_called()

    def test_tts_results_require_exact_coverage_identity_path_and_duration(self):
        with tempfile.TemporaryDirectory() as folder:
            wav = str(Path(folder) / "line.wav")
            sf.write(wav, np.sin(np.arange(4800) / 10), 48000)
            tasks = [{"index": 0, "speaker_id": "S", "out_wav": wav}]
            good = {"index": 0, "speaker_id": "S", "wav": wav, "duration": .1}
            self.assertEqual(validate_tts_results(tasks, [good])[0]["duration"], .1)
            for results in ([], [good, good], [{**good, "speaker_id": "other"}], [{**good, "duration": .5}], [{**good, "wav": "other.wav"}]):
                with self.assertRaises(ValueError):
                    validate_tts_results(tasks, results)

    def test_subtitles_use_vi_names_and_reject_empty_or_zero_ms_cues(self):
        _, script = self.fixture()
        with tempfile.TemporaryDirectory() as folder:
            paths = write_subtitles(script["lines"], Path(folder))
            self.assertIn("Hạ Minh Dao: Xin chào", paths[0].read_text())
            for lines in ([], [{**script["lines"][0], "text_vi": ""}],
                          [{**script["lines"][0], "start": 0, "end": .00001}]):
                with self.assertRaises(ValueError):
                    write_subtitles(lines, Path(folder))
        with self.assertRaises(ValueError):
            timecode(math.nan)

    def test_vfr_plan_uses_real_pts_not_average_fps(self):
        times = [0, .02, .1, .5, .6, 1.5]
        windows = [{"start": .55, "end": .65}]
        plan = pts_frame_plan(windows, times, .25)
        self.assertEqual(plan, [{"frame_index": 4, "time": .6, "window_id": 0}])
        self.assertEqual(pts_frame_plan([{"start": .7, "end": .8}], times, .25), [])

    def test_video_probe_fails_on_missing_duplicate_or_offset_pts(self):
        for data in ({"frames": []}, {"frames": [{"best_effort_timestamp_time": 0}, {"best_effort_timestamp_time": 0}]},
                     {"frames": [{"best_effort_timestamp_time": 1}], "format": {"duration": 2}}):
            with patch("subprocess.check_output", return_value=json.dumps(data)), self.assertRaises(ValueError):
                probe_video_timeline("mock")


if __name__ == "__main__":
    unittest.main()
