"""Independent Chinese CTC timing audit for Whisper word timestamps."""
from __future__ import annotations


def align_chinese(audio, sr: int, segments: list[dict], model_id: str = 'jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn', device: str = 'cpu') -> list[dict]:
    import numpy as np
    import torch
    import torchaudio
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    from scipy.signal import resample_poly
    from .identity import normalized
    if sr != 16000:
        audio = resample_poly(audio, 16000, sr)
    processor = Wav2Vec2Processor.from_pretrained(model_id)
    model = Wav2Vec2ForCTC.from_pretrained(model_id).to(device).eval()
    vocab = processor.tokenizer.get_vocab()
    blank = processor.tokenizer.pad_token_id
    targets, ownership = [], []
    words = []
    for s in segments:
        for w in s.get('words') or [{'word':s['text'], 'start':s['start'], 'end':s['end']}]:
            wi = len(words)
            words.append({**w, 'asr_index':s['index']})
            for c in normalized(w['word']):
                if c in vocab and vocab[c] != blank:
                    targets.append(vocab[c]); ownership.append(wi)
    if not targets:
        raise ValueError('No alignable Chinese tokens')
    # Context overlaps are discarded on stitching, not duplicated on the timeline.
    emissions, times = [], []
    for offset in np.arange(0, len(audio) / 16000, 20.0):
        a = max(0.0, float(offset) - 1.0)
        b = min(len(audio) / 16000, float(offset) + 21.0)
        chunk = audio[int(a * 16000):int(b * 16000)]
        inputs = processor(chunk, sampling_rate=16000, return_tensors='pt').to(device)
        with torch.inference_mode():
            logits = model(**inputs).logits[0].float().cpu()
        ts = a + (np.arange(len(logits)) + 0.5) * (b - a) / len(logits)
        keep = (ts >= offset) & (ts < offset + 20.0)
        emissions.append(logits[torch.tensor(keep)]); times.extend(ts[keep].tolist())
    del model
    log_probs = torch.cat(emissions).log_softmax(-1).contiguous().unsqueeze(0)
    target = torch.tensor(targets, dtype=torch.int64).unsqueeze(0)
    paths, scores = torchaudio.functional.forced_align(log_probs, target, blank=blank)
    path, probs = paths[0].tolist(), scores[0].exp().tolist()
    aligned = torchaudio.functional.merge_tokens(paths[0], scores[0].exp(), blank=blank)
    if len(aligned) != len(targets):
        raise ValueError('CTC token count mismatch; timing audit cannot be trusted')
    token_by_word = {}
    for i, token in enumerate(aligned):
        token_by_word.setdefault(ownership[i], []).append(token)
    step = float(np.median(np.diff(times)))
    result = []
    for wi, word in enumerate(words):
        tokens = token_by_word.get(wi, [])
        if not tokens:
            result.append({**word, 'alignment_status':'unsupported_token', 'alignment_score':None})
            continue
        start = max(0.0, times[int(tokens[0].start)] - step / 2)
        end = times[min(len(times)-1, int(tokens[-1].end)-1)] + step / 2
        result.append({**word, 'whisper_start':word['start'], 'whisper_end':word['end'],
                       'start':round(start,3), 'end':round(end,3),
                       'alignment_score':round(float(np.mean([float(t.score) for t in tokens])),4),
                       'alignment_status':'ctc_aligned', 'alignment_model':model_id})
    return result
