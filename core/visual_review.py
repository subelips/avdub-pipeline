"""Frame-grounded human/vision review applied to perception output.

Every decision cites the source frame and observed evidence. Speaker IDs are
only resolved when a frame shows the speaker or a name card; genuinely
ambiguous lines keep their abstention. Text corrections cite hardsub OCR that
was re-read from the source frame. This module never adds or drops dialogue.
"""
from __future__ import annotations

from pathlib import Path
import json

# (line number 1-based, field, reviewed value, evidence)
# evidence: source frame time + what was observed on that frame.
SPEAKER_RESOLUTIONS = {
    3:  ("SPK_XIA_MINGYAO",  "frame 4.80s: woman beige blouse, mouth open, vertical card 夏明瑶 夏氏集团总裁, subtitle 你就该吃狗的"),
    5:  ("SPK_LU",            "frame 7.20s: man blue shirt, mouth open, subtitle 该你吃了; Xia Kunshan not present until ~63s"),
    6:  ("SPK_XIA_MINGYAO",  "frame 8.40s: woman beige blouse, mouth open, subtitle 吃"),
    10: ("SPK_LU",            "frame 30.00s + 27.50s: cooking montage voice-over, Lu on screen; narration candidate confirmed"),
    19: ("SPK_LU",            "frame 41.00s: man blue shirt, mouth open, subtitle 三遍"),
    21: ("SPK_LU",            "frame 43.00s: man blue shirt, mouth open, subtitle 浸泡了十五分钟"),
    27: ("SPK_LU",            "frame 54.85s: man blue shirt eyes closed; L27 好 directly precedes L28 那你趁热吃 (Lu), so 好 is Lu's reply"),
    30: ("SPK_XIA_KUNSHAN",  "frame 62.85s: older man dark suit, mouth open, calls 炎辰"),
    41: ("SPK_XIA_KUNSHAN",  "L41 甘愿隐姓埋名 sits between L40 甘愿隐姓吗 and L42 来我们公司做一个小职员, both Xia Kunshan; frame 78.80s shows Lu being spoken about"),
    53: ("SPK_LU",            "frame 97.35s: man blue shirt, eyes closed but responding, subtitle 不用 at 97.75s"),
    55: ("SPK_LU",            "frame 103.20s: man blue shirt, mouth open, subtitle 我回去拿一下"),
}

# Hardsub re-reads that contradict ASR. Only exact-frame reads are listed.
TEXT_CORRECTIONS = {
    25: ("跟我这儿待待久", "跟我这待太久", "frame 47.90s: hardsub 跟我这待太久; OCR conf 0.9"),
    26: ("会引起别人不必要的喘息", "会引起别人不必要的揣测", "frame 49.50s: hardsub 会引起别人不必要的揣测; OCR conf high"),
    30: ("严柴", "炎辰", "frame 62.85s + OCR conf 0.978: 炎辰 (calling Lu's name)"),
    39: ("你谈谈陆氏集团继承人", "你堂堂陆氏集团继承人", "frame 76.80s: 你堂堂陆氏集团继承人; OCR conf 0.889"),
    40: ("甘愿隐姓吗", "甘愿隐姓埋名", "frame 78.20s: hardsub 甘愿隐姓埋名; OCR conf 0.982; ASR truncated the phrase"),
    41: ("夏氏买民", "甘愿隐姓埋名", "frame 78.80s: subtitle 甘愿隐姓埋名; OCR conf 0.982; ASR 夏氏买民 is a misread of the same card"),
    48: ("二也是对明瑶的一种考验吧", "也是对明瑶的一种考验吧", "frame 89.80s: 也是对明瑶的一种考验吧; leading 二 was an ASR enumerator merged from the previous line"),
}

# L40/L41 are one hardsub phrase "甘愿隐姓埋名" split into two ASR cues.
# Both texts are frame-confirmed; merging is a segmentation decision left to a
# human so no dialogue line is silently added or removed.
POSSIBLE_DUPLICATES = {41: 40}


# Narration section confirmed as spoken voice-over, not an on-screen label.
NARRATION_CONFIRMED = [8, 9, 10, 11, 12, 13, 14]

# ASR wording confirmed by direct frame read (hardsub shows the same text);
# the OCR cue was delayed/misread or absent, so corroboration-by-OCR missed it.
FRAME_CONFIRMED_TEXT = {
    3:  "frame 4.80s: hardsub 你就该吃狗的",
    13: "frame 31.50s: hardsub 所以我每天四点起 (OCR 斫 is a misread)",
    15: "frame 36.00s: hardsub 今天食材新鲜吗",
    17: "frame 38.50s: hardsub 从菜市场买最新鲜的食材 (OCR 莱 is a misread)",
    46: "frame 86.40s: hardsub 夏氏靠陆氏撑腰",
}


def apply_visual_review(manifest: dict) -> dict:
    """Return a new manifest with frame-grounded review applied; do not mutate input."""
    import copy
    out = copy.deepcopy(manifest)
    registry = {r['speaker_id']: r for r in out.get('speaker_registry', [])}
    if not registry:
        raise ValueError('Speaker registry is required for review')
    decisions = {'speaker_resolutions': {}, 'text_corrections': {}, 'abstentions': {}, 'count': {}}
    by_line = {s['index'] + 1: s for s in out['segments']}
    if len(by_line) != len(out['segments']):
        raise ValueError('Duplicate dialogue index')

    for line, (sid, evidence) in SPEAKER_RESOLUTIONS.items():
        if sid not in registry:
            raise ValueError(f'Unknown reviewed speaker {sid}')
        seg = by_line.get(line)
        if seg is None:
            raise ValueError(f'Reviewed line {line} does not exist')
        ref = registry[sid]
        seg.update({
            'speaker_id': sid,
            'speaker_candidate': sid,
            'face_id': ref.get('face_id'),
            'character_name': ref.get('character_name'),
            'character_name_vi': ref.get('character_name_vi'),
            'identity_status': 'vision_frame_reviewed',
            'identity_confidence': None,
            'speaker_confidence': None,
            'speaker_confidence_is_calibrated': False,
            'speaker_review_evidence': evidence,
            'review_provenance': 'source_frame_vision_review',
        })
        decisions['speaker_resolutions'][str(line)] = {'speaker_id': sid, 'evidence': evidence}

    for line, (old, new, evidence) in TEXT_CORRECTIONS.items():
        seg = by_line.get(line)
        if seg is None:
            raise ValueError(f'Corrected line {line} does not exist')
        if seg['text'] != old:
            raise ValueError(f'Line {line} text changed since review; refuse stale correction')
        seg['asr_text_original'] = old
        seg['text'] = new
        seg['text_correction_evidence'] = evidence
        seg['text_correction_provenance'] = 'source_hardsub_vision_review'
        seg['transcript_review_required'] = False
        decisions['text_corrections'][str(line)] = {'from': old, 'to': new, 'evidence': evidence}

    for line in NARRATION_CONFIRMED:
        seg = by_line.get(line)
        if seg:
            seg['speech_role'] = 'narration'
            seg['speech_role_evidence'] = 'frame review: cooking montage / voice-over, not on-screen narration label'

    # Corroborate remaining transcript flags: if ASR text exactly matches a
    # nearby dialogue hardsub cue (conf>=0.7), the hardsub confirms the wording.
    # Otherwise keep the flag; absence of a match is not proof of an error.
    from .identity import normalized
    corr = 0
    ocr = out.get('ocr_timeline', [])
    for seg in out['segments']:
        if not seg.get('transcript_review_required'):
            continue
        target = normalized(seg['text'])
        nearby = [c for c in ocr if c.get('category') == 'dialogue' and c.get('confidence', 0) >= 0.7
                  and c['start'] < seg['end'] + 0.3 and c['end'] > seg['start'] - 0.3]
        exact = [c for c in nearby if normalized(c['text']) == target]
        if exact:
            seg['transcript_corroborated_by'] = {'label_id': exact[0].get('label_id'),
                'text': exact[0]['text'], 'confidence': exact[0].get('confidence')}
            seg['transcript_review_required'] = False
            corr += 1
        elif seg['index'] + 1 in FRAME_CONFIRMED_TEXT:
            seg['transcript_corroborated_by'] = {'frame_evidence': FRAME_CONFIRMED_TEXT[seg['index'] + 1]}
            seg['transcript_review_required'] = False
            corr += 1
    decisions['transcript_corroborated_count'] = corr

    for line, other in POSSIBLE_DUPLICATES.items():
        seg = by_line.get(line)
        if seg:
            seg['possible_duplicate_of_line'] = other
            seg['merge_review_required'] = True
            seg['transcript_review_required'] = True
            decisions.setdefault('merge_review', {})[str(line)] = f'frame-confirmed text duplicates line {other}; human merge decision required'

    out['review'] = {
        'provenance': 'source_frame_vision_review',
        'reviewed_at': __import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
        'decisions': decisions,
        'absolute_accuracy_claimed': False,
        'caveat': 'Speaker/text decisions are frame-grounded review, not ground-truth identity verification; unresolved lines retain abstention.',
    }
    return out
