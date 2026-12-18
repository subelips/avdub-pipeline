"""Recognize upright Chinese characters arranged in vertical title columns."""
from __future__ import annotations


def recognize_vertical(reader, image, polygon, *, min_ratio: float = 1.8) -> tuple[str, float, dict] | None:
    import cv2
    import numpy as np
    from .identity import normalized
    pts = np.asarray(polygon, dtype=float)
    x1, y1 = np.floor(pts.min(axis=0)).astype(int)
    x2, y2 = np.ceil(pts.max(axis=0)).astype(int)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
    width, height = x2 - x1, y2 - y1
    if width < 10 or height / width < min_ratio:
        return None
    crop = image[y1:y2,x1:x2]
    estimated = max(2, min(12, round(height / width)))
    candidates = []
    for n in sorted({estimated, max(2,estimated-1), min(12,estimated+1)}):
        parts = [crop[round(i*height/n):round((i+1)*height/n)] for i in range(n)]
        if any(not p.size for p in parts):
            continue
        strip = np.concatenate([cv2.resize(p,(96,96)) for p in parts],axis=1)
        results = reader.readtext(strip, detail=1, paragraph=False)
        text = ''.join(str(t).strip() for _,t,c in results)
        conf = float(np.mean([float(c) for _,t,c in results])) if results else 0
        chars = len(normalized(text))
        if chars < 2:
            continue
        score = conf - abs(chars-n)/max(1,n)*0.15
        candidates.append((score,text,conf,n))
    if not candidates:
        return None
    _,text,conf,n = max(candidates)
    return text, conf, {'ocr_layout':'vertical_character_strip','estimated_characters':n,
                        'confidence_is_calibrated':False}
