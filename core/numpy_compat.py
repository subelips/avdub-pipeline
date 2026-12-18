"""Compatibility shims for numpy 2.x when a dependency still expects numpy 1.x.

PaddleOCR 2.9.1 pulls in imgaug 0.4.0, which reads ``numpy.sctypes`` (removed
in numpy 2.0). Kaggle's Python 3.13 image ships numpy 2.x with a matching
scipy; downgrading numpy in place leaves a mixed install whose lazy
``numpy.char``/``numpy.rec`` imports crash scipy's ``from numpy import *``.
Keeping numpy 2.x and shimming the one removed alias is safer than fighting
the package manager, so call :func:`ensure_numpy1_aliases` before importing
PaddleOCR. The shim is additive and no-ops on numpy 1.x.
"""
from __future__ import annotations


def ensure_numpy1_aliases() -> None:
    """Restore numpy 1.x aliases that numpy 2.x removed and old deps require."""
    import numpy as np

    major = int(np.__version__.split(".", 1)[0])
    if major < 2:
        return
    # imgaug 0.4.0 (PaddleOCR 2.9.1 dependency) uses np.sctypes['float'].
    if not hasattr(np, "sctypes"):
        np.sctypes = {
            "int": [np.int8, np.int16, np.int32, np.int64],
            "uint": [np.uint8, np.uint16, np.uint32, np.uint64],
            "float": [np.float16, np.float32, np.float64,
                      getattr(np, "float128", np.float64)],
            "complex": [np.complex64, np.complex128,
                        getattr(np, "complex256", np.complex128)],
            "others": [bool, object, str, bytes],
        }
