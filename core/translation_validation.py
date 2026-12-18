"""Prevent silent source-language fallback and identity reassignment."""
import re


def validate_translation_coverage(segments: list[dict], translated: list[dict]) -> dict:
    expected = {s['index']:s for s in segments}
    if len(expected) != len(segments):
        raise ValueError('Duplicate source indexes')
    result = {}
    for item in translated:
        idx = item.get('index')
        if idx not in expected or idx in result:
            raise ValueError('Unexpected or duplicate translation index')
        text = str(item.get('text_vi') or '').strip()
        if not text or re.search(r'[\u4e00-\u9fff]', text):
            raise ValueError(f'Missing or non-Vietnamese translation for dialogue {idx}')
        if item.get('speaker_id') != expected[idx].get('speaker_id'):
            raise ValueError(f'Speaker reassignment in translation {idx}')
        result[idx] = item
    if set(result) != set(expected):
        raise ValueError('Translation coverage is incomplete; refusing source-language fallback')
    return result
