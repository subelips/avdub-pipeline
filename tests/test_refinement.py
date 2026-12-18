import unittest
from core.dialogue_alignment import refine_aligned
from core.timing import plan_complete_speech, TimingFitError
from core.character_evidence import attach_reviewed_evidence
from synthesis.run_synthesis import build_filter_script


class RefinementTests(unittest.TestCase):
    def test_pause_always_splits_even_single_character(self):
        source = [{'index':0,'start':0,'end':10.4,'text':'吃饭','words':[{'word':'吃','start':0,'end':.4},{'word':'饭','start':10,'end':10.4}]}]
        lines = refine_aligned(source, [], [])
        self.assertEqual([x['text'] for x in lines], ['吃','饭'])
        self.assertTrue(all(x['end']-x['start'] < 1 for x in lines))

    def test_ocr_does_not_cut_at_nearest_delayed_word(self):
        source = [{'index':0,'start':0,'end':2.4,'text':'你的饭给狗吃了','words':[{'word':w,'start':i*.3,'end':(i+1)*.3} for i,w in enumerate('你的饭给狗吃了')]}]
        cue = [{'label_id':'A','start':.9,'end':2.5,'text':'你的饭给狗吃了','category':'dialogue'}]
        lines = refine_aligned(source, [], cue)
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]['text'], '你的饭给狗吃了')

    def test_enumerator_remains_attached_without_matching_a_target_count(self):
        words=[{'word':'二','start':0,'end':.2},{'word':'也是','start':.2,'end':.5},{'word':'考验','start':.5,'end':.9}]
        source=[{'index':0,'start':0,'end':.9,'text':'二也是考验','words':words}]
        cues=[{'label_id':'C','start':.2,'end':.9,'text':'也是考验','category':'dialogue'}]
        lines=refine_aligned(source,[],cues)
        self.assertEqual([x['text'] for x in lines],['二也是考验'])

    def test_timing_can_borrow_silence_without_trimming(self):
        clips = [{'index':0,'start':0,'target_duration':1,'generated_duration':1.6},{'index':1,'start':2,'target_duration':1,'generated_duration':1}]
        fitted = plan_complete_speech(clips, 4)
        self.assertGreater(fitted[0]['borrowed_silence_seconds'], 0)
        self.assertLessEqual(fitted[0]['generated_duration']/fitted[0]['applied_atempo'], fitted[0]['target_duration']+.01)
        self.assertLess(fitted[0]['target_duration'], 2)

    def test_dense_timing_preserves_audio_and_marks_speed(self):
        fitted = plan_complete_speech([{'index':0,'start':0,'target_duration':1,'generated_duration':1.6},{'index':1,'start':1,'target_duration':1,'generated_duration':1}], 3)
        self.assertTrue(fitted[0]['speed_review_required'])
        self.assertEqual(fitted[0]['applied_atempo'],1.6)

    def test_infeasible_timing_blocks_instead_of_cutting_words(self):
        with self.assertRaises(TimingFitError):
            plan_complete_speech([{'index':0,'start':0,'target_duration':1,'generated_duration':3},{'index':1,'start':1,'target_duration':1,'generated_duration':1}], 3)
        with self.assertRaises(ValueError):
            build_filter_script([{'index':0,'start':0,'target_duration':1,'generated_duration':3}],1,2,atempo_min=.85,atempo_max=1.25,bgm_volume=.4)

    def test_face_evidence_does_not_claim_visibility_or_calibrated_probability(self):
        visual = {'face_registry':[{'face_id':'F','character_name':'测试角色','name_status':'reviewed_source_name_card','thumbnail':'F.jpg','time':1,'text':'测试角色','evidence_type':'reviewed_source_name_card'}], 'face_timeline':[]}
        evidence = {'speaker_face_anchors':[{'speaker_id':'S','face_id':'F','audio_intervals':[{'start':1,'end':2}], 'evidence_type':'reviewed_visual_speech_anchor'}]}
        lines, reg = attach_reviewed_evidence([{'index':0,'start':3,'end':4,'speaker_id':'S'}],visual,evidence)
        self.assertEqual(lines[0]['face_id'],'F')
        self.assertFalse(lines[0]['face_visible_during_line'])
        self.assertIsNone(reg[0]['identity_confidence'])
        self.assertFalse(reg[0]['independent_accuracy_verified'])

    def test_vector_classification_abstains_on_tied_references(self):
        from core.audio_reference import classify_vectors
        rows = classify_vectors([[1,0],[0,1]], {'S1':[[1,0]], 'S2':[[1,0]]})
        self.assertTrue(all(r['speaker_id'] is None for r in rows))
        self.assertTrue(all(not r['speaker_confidence_is_calibrated'] for r in rows))

    def test_translation_cannot_fallback_or_reassign_speakers(self):
        from core.translation_validation import validate_translation_coverage
        source = [{'index':0,'speaker_id':'S1'}]
        for translated in [[], [{'index':0,'speaker_id':'S1','text_vi':'中文'}], [{'index':0,'speaker_id':'S2','text_vi':'Xin chào'}]]:
            with self.assertRaises(ValueError):
                validate_translation_coverage(source, translated)
        self.assertEqual(len(validate_translation_coverage(source,[{'index':0,'speaker_id':'S1','text_vi':'Xin chào'}])),1)

    def test_unproven_character_names_are_rejected(self):
        with self.assertRaises(ValueError):
            attach_reviewed_evidence([], {'face_registry':[], 'face_timeline':[]}, {'speaker_face_anchors':[{'speaker_id':'S','face_id':'F'}]})


if __name__ == '__main__':
    unittest.main()
