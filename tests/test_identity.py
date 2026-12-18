"""CPU-only regression tests; no model downloads or Kaggle quota required."""
import unittest

from core.deliverables import timecode
from core.identity import fuse_identities, quality_report, refine_dialogue
from translation.run_translation import build_speaker_registry, map_hint_to_speaker
from synthesis.run_synthesis import build_filter_script


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.source = [{"index": 0, "start": 0, "end": 3, "text": "甲乙丙丁",
                        "words": [{"word": w, "start": i * 0.7, "end": i * 0.7 + 0.6} for i, w in enumerate("甲乙丙丁")]}]
        self.turns = [{"start": 0, "end": 1.3, "speaker_id": "SPK_01", "confidence": 0.9},
                      {"start": 1.3, "end": 3, "speaker_id": "SPK_02", "confidence": 0.9}]

    def test_turn_boundary_preserves_text(self):
        lines = refine_dialogue(self.source, self.turns, [])
        self.assertEqual(len(lines), 2)
        self.assertEqual("".join(s["text"] for s in lines), "甲乙丙丁")
        self.assertEqual([s["speaker_id"] for s in lines], ["SPK_01", "SPK_02"])

    def test_no_fabricated_benchmark_lines(self):
        lines = refine_dialogue(self.source, self.turns, [])
        report = quality_report(lines, [{}, {}], 55, 3)
        self.assertEqual(report["dialogue_count_delta"], -53)
        self.assertTrue(report["review_required"])
        self.assertFalse(report["speaker_count_is_independent_validation"])

    def test_ambiguous_faces_and_names_abstain(self):
        lines = refine_dialogue(self.source, self.turns, [])
        _, registry = fuse_identities(lines, [{"face_id": "FACE_001"}], [], [])
        self.assertTrue(all(r["face_id"] is None and r["character_name"] is None for r in registry))

    def test_motion_links_are_global(self):
        lines = refine_dialogue(self.source, self.turns, [])
        frames = [{"time": i * 0.2, "faces": [{"face_id": "FACE_001" if i < 7 else "FACE_002", "mouth_motion": 0.08}]} for i in range(15)]
        result, registry = fuse_identities(lines, [{"face_id": "FACE_001"}, {"face_id": "FACE_002"}], frames, [])
        self.assertTrue(all(r["face_id"] for r in registry))
        self.assertEqual(len({r["face_id"] for r in registry}), 2)
        self.assertTrue(all(r["character_name"] is None for r in result))

    def test_translation_does_not_merge_similar_profiles(self):
        p = {"speaker_clusters": [{"id": f"SPK_{i:02d}", "ref_wav": f"ref_{i}.wav"} for i in (1, 2, 3)],
             "speaker_registry": [{"speaker_id": f"SPK_{i:02d}", "description": "same clothing"} for i in (1, 2, 3)]}
        self.assertEqual(len(build_speaker_registry(p)), 3)
        with self.assertRaises(ValueError):
            map_hint_to_speaker("UNKNOWN", build_speaker_registry(p))

    def test_atempo_uses_generated_over_target(self):
        text = build_filter_script([{"start": 1, "target_duration": 2, "generated_duration": 2.4}], 1, 2,
                                   atempo_min=0.85, atempo_max=1.25, bgm_volume=0.45)
        self.assertIn("atempo=1.20000", text)

    def test_mux_preserves_silent_video_tail(self):
        text = build_filter_script([{ "start": 1, "target_duration": 2, "generated_duration": 2}], 1, 2,
                                  atempo_min=0.85, atempo_max=1.25, bgm_volume=0.45, total_duration=122.578)
        self.assertIn("apad,atrim=duration=122.578[voice_full]", text)
        self.assertIn("[voice_full]asplit", text)

    def test_timecodes(self):
        self.assertEqual(timecode(122.578), "00:02:02,578")


if __name__ == "__main__":
    unittest.main()
