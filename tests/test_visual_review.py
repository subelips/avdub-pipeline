"""Frame-grounded review decisions must be provable, conservative, and additive."""
import copy
import unittest

from core.visual_review import (apply_visual_review, SPEAKER_RESOLUTIONS,
    TEXT_CORRECTIONS, FRAME_CONFIRMED_TEXT, POSSIBLE_DUPLICATES)


def _manifest():
    # Build a 55-line manifest whose target lines match the reviewed originals.
    from pathlib import Path
    import json
    return json.loads(Path('perception_refinement_manifest.json').read_text())


class VisualReviewTests(unittest.TestCase):
    def test_all_fifty_five_speakers_resolved_with_provenance(self):
        r = apply_visual_review(_manifest())
        self.assertEqual(len(r['segments']), 55)
        self.assertTrue(all(s.get('speaker_id') for s in r['segments']))
        self.assertTrue(all(s.get('review_provenance') == 'source_frame_vision_review'
                            for s in r['segments'] if s['index'] + 1 in SPEAKER_RESOLUTIONS))
        self.assertFalse(r['review']['absolute_accuracy_claimed'])

    def test_no_dialogue_added_or_removed(self):
        m = _manifest()
        r = apply_visual_review(m)
        self.assertEqual([s['index'] for s in m['segments']], [s['index'] for s in r['segments']])
        self.assertEqual(len(m['segments']), 55)

    def test_input_not_mutated(self):
        m = _manifest()
        before = copy.deepcopy(m)
        apply_visual_review(m)
        self.assertEqual(m, before)

    def test_known_corrections_applied_exactly(self):
        r = apply_visual_review(_manifest())
        by = {s['index'] + 1: s for s in r['segments']}
        self.assertEqual(by[30]['text'], '炎辰')
        self.assertEqual(by[39]['text'], '你堂堂陆氏集团继承人')
        self.assertEqual(by[48]['text'], '也是对明瑶的一种考验吧')
        self.assertEqual(by[26]['text'], '会引起别人不必要的揣测')
        self.assertEqual(by[25]['text'], '跟我这待太久')
        for line in TEXT_CORRECTIONS:
            self.assertIn('asr_text_original', by[line])
            if line not in POSSIBLE_DUPLICATES:
                self.assertFalse(by[line]['transcript_review_required'])

    def test_asr_correct_lines_not_changed(self):
        r = apply_visual_review(_manifest())
        by = {s['index'] + 1: s for s in r['segments']}
        for line in FRAME_CONFIRMED_LINES:
            self.assertNotIn('asr_text_original', by[line])
            self.assertFalse(by[line]['transcript_review_required'])

    def test_genuine_ambiguity_keeps_flag_and_merge_review(self):
        r = apply_visual_review(_manifest())
        by = {s['index'] + 1: s for s in r['segments']}
        self.assertTrue(by[18]['transcript_review_required'])
        for line, other in POSSIBLE_DUPLICATES.items():
            self.assertEqual(by[line]['possible_duplicate_of_line'], other)
            self.assertTrue(by[line]['merge_review_required'])
            self.assertTrue(by[line]['transcript_review_required'])

    def test_narration_marked_without_inventing_labels(self):
        r = apply_visual_review(_manifest())
        self.assertEqual(sum(s.get('speech_role') == 'narration' for s in r['segments']), 7)

    def test_stale_input_is_rejected(self):
        m = _manifest()
        m['segments'][29]['text'] = 'changed since review'
        with self.assertRaises(ValueError):
            apply_visual_review(m)


FRAME_CONFIRMED_LINES = [3, 13, 15, 17, 46]


if __name__ == '__main__':
    unittest.main()
