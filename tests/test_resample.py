"""Resample helper works with scipy and degrades safely without it."""
import builtins
import unittest

import numpy as np

from core.utils import resample_audio


class ResampleTests(unittest.TestCase):
    def setUp(self):
        self.sr = 48000
        self.target = 16000
        t = np.arange(self.sr) / self.sr
        self.tone = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    def test_identity_when_rates_match(self):
        out = resample_audio(self.tone, self.sr, self.sr)
        self.assertIs(out, self.tone)

    def test_scipy_path_preserves_length_and_content(self):
        out = resample_audio(self.tone, self.sr, self.target)
        self.assertEqual(len(out), self.target)
        self.assertGreater(float(np.max(np.abs(out))), 0.05)

    def test_numpy_fallback_when_scipy_missing(self):
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "scipy.signal" or name.startswith("scipy.signal."):
                raise ModuleNotFoundError("No module named 'numpy.rec'")
            return real_import(name, *args, **kwargs)

        builtins.__import__ = fake_import
        try:
            out = resample_audio(self.tone, self.sr, self.target)
        finally:
            builtins.__import__ = real_import
        self.assertEqual(len(out), self.target)
        self.assertGreater(float(np.max(np.abs(out))), 0.05)

    def test_stereo_shape_preserved(self):
        stereo = np.stack([self.tone, self.tone], axis=1)
        out = resample_audio(stereo, self.sr, self.target)
        self.assertEqual(out.shape, (self.target, 2))


if __name__ == "__main__":
    unittest.main()
