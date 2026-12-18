"""Actual FFmpeg integration, including speech-tail and silent video-tail checks."""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from core.media_timeline import probe_video_timeline
from core.timing import plan_complete_speech
from synthesis.run_synthesis import mux_video


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
class FFmpegIntegrityTests(unittest.TestCase):
    def test_complete_speech_marker_and_full_video_tail_survive_mux(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, bgm, voice, output = (root / name for name in ("source.mp4", "bgm.wav", "voice.wav", "final.mp4"))
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=160x96:r=25:d=4",
                            "-c:v", "mpeg4", "-pix_fmt", "yuv420p", str(source)], check=True, timeout=60)
            sr = 48000
            t = np.arange(round(1.6 * sr)) / sr
            speech = .2 * np.sin(2 * np.pi * np.where(t >= 1.4, 1800, 440) * t)
            sf.write(voice, speech, sr)
            sf.write(bgm, np.zeros(sr * 4), sr)
            clips = plan_complete_speech([{"index": 0, "start": .1, "target_duration": 1,
                                          "generated_duration": sf.info(voice).duration, "wav": str(voice)}], 4)
            self.assertGreater(clips[0]["borrowed_silence_seconds"], 0)
            # Exercise the full planned slot: the marker lies in borrowed silence.
            clips[0]["target_duration"] = 1.28
            clips[0]["wav"] = str(voice)
            settings = SimpleNamespace(atempo_min=.85, atempo_max=1.25, bgm_volume=.45)
            mux_video(clips, bgm, source, output, settings)
            media = probe_video_timeline(str(output))
            self.assertAlmostEqual(media["duration_sec"], 4, delta=.04)
            self.assertEqual(len(media["frame_timestamps"]), 100)
            raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(output), "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"], timeout=60)
            audio = np.frombuffer(raw, dtype="float32")
            self.assertGreaterEqual(len(audio) / sr, 3.98)
            marker = audio[round(1.25 * sr):round(1.33 * sr)]
            spectrum = np.abs(np.fft.rfft(marker))
            frequency = np.fft.rfftfreq(len(marker), 1 / sr)[int(spectrum.argmax())]
            self.assertAlmostEqual(frequency, 1800, delta=50)
            self.assertGreater(float(np.sqrt(np.mean(marker ** 2))), .001)
            tail = audio[round(3.3 * sr):round(3.7 * sr)]
            self.assertLess(float(np.max(np.abs(tail))), .001)

    def test_variable_frame_rate_pts_are_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / "vfr.mp4"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x96:r=25:d=2",
                "-vf", "select='if(lt(t,1),not(mod(n,2)),not(mod(n,5)))'", "-fps_mode", "vfr",
                "-c:v", "mpeg4", str(video)], check=True, timeout=60)
            times = probe_video_timeline(str(video))["frame_timestamps"]
            intervals = np.diff(times)
            self.assertGreater(len(set(round(x, 3) for x in intervals)), 1)
            self.assertTrue(np.all(intervals > 0))


if __name__ == "__main__":
    unittest.main()
