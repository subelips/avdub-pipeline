"""Prevent silent source-language fallback and identity reassignment."""
import re


def validate_translation_coverage(segments: list[dict], translated: list[dict]) -> dict:
    expected = {s['index']:s for s in segments}
    if any(type(s['index']) is not int or s['index'] < 0 for s in segments) or len(expected) != len(segments):
        raise ValueError('Duplicate source indexes')
    result = {}
    for item in translated:
        idx = item.get('index')
        if type(idx) is not int or idx not in expected or idx in result:
            raise ValueError('Unexpected or duplicate translation index')
        value = item.get('text_vi')
        text = value.strip() if isinstance(value, str) else ''
        from .identity import normalized
        # This rejects missing speech, markup, and source-script leakage; it is
        # not a calibrated Vietnamese-language or semantic accuracy detector.
        forbidden = r'[\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af\u3040-\u30ff\uac00-\ud7af]'
        if not text or not any(c.isalpha() for c in text) or re.search(forbidden, text) or any(c in text for c in ('{', '}', '```', '\x00')) or (expected[idx].get('text') and normalized(text) == normalized(expected[idx]['text'])):
            raise ValueError(f'Missing or non-Vietnamese translation for dialogue {idx}')
        if item.get('speaker_id') != expected[idx].get('speaker_id'):
            raise ValueError(f'Speaker reassignment in translation {idx}')
        result[idx] = item
    if set(result) != set(expected):
        raise ValueError('Translation coverage is incomplete; refusing source-language fallback')
    return result
