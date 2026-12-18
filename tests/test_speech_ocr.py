import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from core.speech_ocr import PaddleDBReader, collect_speech_ocr, speech_frame_plan, speech_windows


class SpeechOCRTests(unittest.TestCase):
    def test_words_prevent_ocr_inside_coarse_segment_silence(self):
        asr = [{"index": 7, "start": 0, "end": 20, "text": "吃饭", "words": [
            {"word": "吃", "start": 1, "end": 1.4},
            {"word": "饭", "start": 15, "end": 15.4}]}]
        windows = speech_windows(asr, 20)
        self.assertEqual([(w["start"], w["end"]) for w in windows], [(1, 1.4), (15, 15.4)])
        plan = speech_frame_plan(windows, 25)
        self.assertTrue(plan)
        self.assertTrue(all(1 <= p["time"] < 1.4 or 15 <= p["time"] < 15.4 for p in plan))

    def test_touching_words_merge_but_positive_gaps_do_not(self):
        segments = [{"words": [{"word": "一", "start": 0, "end": .5},
                               {"word": "二", "start": .5, "end": 1},
                               {"word": "三", "start": 1.01, "end": 1.3}]}]
        self.assertEqual(len(speech_windows(segments, 2)), 2)

    def test_segment_fallback_requires_nonempty_text(self):
        self.assertEqual(speech_windows([{"start": 1, "end": 2, "text": "话"}], 3)[0]["start"], 1)
        self.assertEqual(speech_windows([{"start": 1, "end": 2, "text": " "}], 3), [])

    def test_invalid_words_do_not_fallback_to_whole_segment(self):
        self.assertEqual(speech_windows([{"start": 0, "end": 10, "text": "话", "words": [
            {"word": "话", "start": math.nan, "end": 1}]}], 10), [])

    def test_invalid_and_out_of_video_spans_are_filtered(self):
        segments = [{"text": "一", "start": -1, "end": .2},
                    {"text": "二", "start": 5, "end": 9},
                    {"text": "三", "start": 9, "end": 8},
                    {"text": "四", "start": 10, "end": math.inf}]
        self.assertEqual([(w["start"], w["end"]) for w in speech_windows(segments, 6)], [(0, .2), (5, 6)])

    def test_short_interval_gets_a_real_frame_when_one_exists(self):
        window = {"start": 1.0, "end": 1.01}
        plan = speech_frame_plan([window], 25)
        self.assertEqual([p["time"] for p in plan], [1.0])
        self.assertEqual(speech_frame_plan([{"start": 1.001, "end": 1.01}], 25), [])

    def test_interval_and_duration_validation(self):
        for interval in (0, -1, math.nan):
            with self.assertRaises(ValueError):
                speech_frame_plan([], 25, interval)
        with self.assertRaises(ValueError):
            speech_windows([], math.inf)

    def test_paddle_adapter_uses_db_and_handles_empty_pages(self):
        engine = Mock()
        polygon = [[0, 0], [20, 0], [20, 10], [0, 10]]
        engine.ocr.return_value = [None, [[polygon, ("吃", .9)]]]
        reader = PaddleDBReader(engine=engine, lang="ch_sim", use_gpu=False)
        self.assertEqual(reader.config["det_algorithm"], "DB")
        self.assertEqual(reader.config["ocr_version"], "PP-OCRv4")
        self.assertEqual(reader.config["lang"], "ch")
        self.assertEqual(reader.readtext("image"), [(polygon, "吃", .9)])
        engine.ocr.assert_called_once_with("image", det=True, rec=True, cls=True)

    def _video(self, folder):
        import cv2
        import numpy as np
        path = Path(folder) / "speech_gate.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (160, 100))
        self.assertTrue(writer.isOpened())
        for i in range(100):
            writer.write(np.full((100, 160, 3), i, dtype="uint8"))
        writer.release()
        return str(path)

    def test_no_speech_never_initializes_ocr(self):
        with tempfile.TemporaryDirectory() as folder:
            factory = Mock(side_effect=AssertionError("OCR must not be initialized"))
            result = collect_speech_ocr(self._video(folder), Path(folder), [], reader_factory=factory)
            factory.assert_not_called()
            self.assertEqual(result["ocr_timeline"], [])
            self.assertEqual(result["ocr_sampling"]["sampled_frames"], 0)
            self.assertFalse(result["ocr_sampling"]["model_initialized"])

    def test_inference_calls_are_gated_and_labels_never_bridge_silence(self):
        polygon = [[20, 30], [100, 30], [100, 50], [20, 50]]
        reader = Mock()
        reader.readtext.return_value = [(polygon, "吃", .95)]
        with tempfile.TemporaryDirectory() as folder:
            result = collect_speech_ocr(self._video(folder), Path(folder), [
                {"start": .5, "end": 1, "text": "吃"},
                {"start": 3, "end": 3.5, "text": "吃"}],
                reader_factory=lambda **kwargs: reader, use_gpu=False)
        audit = result["ocr_sampling"]
        self.assertEqual(audit["outside_speech_frames"], 0)
        self.assertEqual(reader.readtext.call_count, audit["sampled_frames"])
        self.assertTrue(all(.5 <= t < 1 or 3 <= t < 3.5 for t in audit["sampled_timestamps"]))
        self.assertEqual(len(result["ocr_timeline"]), 2)
        self.assertTrue(all(c["end"] <= 1 or c["start"] >= 3 for c in result["ocr_timeline"]))
        self.assertTrue(all(c["text"] == "吃" for c in result["ocr_timeline"]))

    def test_approximate_decoder_seek_cannot_trigger_silent_frame_ocr(self):
        import cv2
        import numpy as np
        cap = Mock()
        cap.isOpened.return_value = True
        cap.set.return_value = True
        cap.read.return_value = (True, np.zeros((100, 160, 3), dtype="uint8"))
        cap.get.side_effect = lambda prop: 25 if prop == cv2.CAP_PROP_FPS else 100 if prop == cv2.CAP_PROP_FRAME_COUNT else 0
        reader = Mock()
        with patch("cv2.VideoCapture", return_value=cap), patch("core.media_timeline.probe_video_timeline", return_value={
                "frame_timestamps": [i / 25 for i in range(100)], "duration_sec": 4,
                "timestamp_source": "test_pts"}):
            result = collect_speech_ocr("approximate-seek", Path("/tmp"),
                [{"start": 1, "end": 2, "text": "话"}], reader_factory=lambda **kw: reader)
        reader.readtext.assert_not_called()
        self.assertEqual(result["ocr_sampling"]["sampled_frames"], 0)
        self.assertGreater(result["ocr_sampling"]["rejected_outside_speech_frames"], 0)

    def test_cached_full_video_ocr_is_not_reused(self):
        import json
        from perception.run_perception import worker_visual
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "checkpoint.json"
            checkpoint.write_text(json.dumps({"face_registry": [], "face_timeline": [],
                "ocr_timeline": [{"text": "stale silent label"}], "duration_sec": 4}))
            with patch("core.face_reconcile.reconcile", side_effect=lambda visual, *args: visual):
                result = worker_visual([{"index": 1}], work_dir=folder,
                    perception_checkpoint=str(checkpoint), assets_base="unused")
        self.assertEqual(result[0]["payload"]["ocr_timeline"], [])
        self.assertEqual(result[0]["payload"]["visual_timeline"], [])

    def test_ocr_worker_passes_asr_and_gated_vlm_timestamps(self):
        from perception.run_perception import worker_speech_ocr, worker_visual_labels
        segments = [{"start": 1, "end": 2, "text": "话"}]
        with patch("core.speech_ocr.collect_speech_ocr", return_value={
                "ocr_timeline": [], "ocr_sampling": {"sampled_timestamps": [1.2]}}) as collect, \
             patch("core.vision_identity.enrich_labels", return_value=[]) as enrich:
            result = worker_speech_ocr([{"index": 0, "visual": {}, "asr_segments": segments}],
                video_path="source.mp4", work_dir="/tmp", ocr_interval_sec=.25,
                ocr_lang="ch", ocr_use_gpu=False)
            enrich.assert_not_called()
            worker_visual_labels([{"index": 0, "visual": result[0]["payload"]}],
                video_path="source.mp4", vlm_model="configured-model")
        self.assertEqual(collect.call_args.args[2], segments)
        self.assertEqual(enrich.call_args.kwargs["sample_times"], [1.2])


if __name__ == "__main__":
    unittest.main()
