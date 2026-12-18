"""numpy 2.x compatibility shim restores aliases old PaddleOCR deps expect."""
import unittest

import numpy as np

from core.numpy_compat import ensure_numpy1_aliases


class NumpyCompatTests(unittest.TestCase):
    def test_sctypes_available_after_shim(self):
        # Simulate numpy 2.x by removing the alias if present.
        had = hasattr(np, "sctypes")
        saved = getattr(np, "sctypes", None)
        if had:
            del np.sctypes
        try:
            ensure_numpy1_aliases()
            self.assertTrue(hasattr(np, "sctypes"))
            self.assertIn("float", np.sctypes)
            self.assertTrue(all(t in (np.float16, np.float32, np.float64,
                                      getattr(np, "float128", np.float64))
                                for t in np.sctypes["float"]))
        finally:
            if saved is not None:
                np.sctypes = saved
            elif hasattr(np, "sctypes"):
                del np.sctypes

    def test_shim_is_idempotent(self):
        ensure_numpy1_aliases()
        first = np.sctypes
        ensure_numpy1_aliases()
        self.assertIs(np.sctypes, first)


if __name__ == "__main__":
    unittest.main()
