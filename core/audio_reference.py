"""Utterance-level, original-audio speaker comparison with explicit references."""
from __future__ import annotations
from pathlib import Path


def classify_vectors(matrix, references: dict, min_similarity: float = 0.2, min_margin: float = 0.08) -> list[dict]:
    import numpy as np
    x = np.asarray(matrix, dtype=float)
    ids = list(references)
    if not ids or x.ndim != 2:
        raise ValueError('Speaker reference matrix is missing')
    centers = np.stack([np.mean(np.asarray(references[sid], dtype=float), axis=0) for sid in ids])
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-9)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    scores = x @ centers.T
    result = []
    for row in scores:
        order = np.argsort(-row)
        best = float(row[order[0]])
        margin = best - float(row[order[1]]) if len(order) > 1 else best
        supported = best >= min_similarity and margin >= min_margin
        result.append({'speaker_id':ids[int(order[0])] if supported else None,
                       'speaker_candidate':ids[int(order[0])], 'speaker_similarity':round(best,4),
                       'speaker_margin':round(margin,4),
                       'speaker_status':'reference_supported_candidate' if supported else 'review_required',
                       'speaker_confidence_is_calibrated':False})
    return result


def compare_original_audio(audio, sr: int, segments: list[dict], anchors: list[dict], work: Path, device: str = 'cpu') -> dict:
    import numpy as np
    import torch
    import torchaudio
    import requests
    from scipy.signal import resample_poly
    if not hasattr(torchaudio, 'list_audio_backends'):
        torchaudio.list_audio_backends = lambda: ['soundfile']
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.lobes.features import Fbank
    from speechbrain.processing.features import InputNormalization
    from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
    work.mkdir(parents=True, exist_ok=True)
    model_path = work / 'embedding_model.ckpt'
    if not model_path.exists():
        r = requests.get('https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/resolve/main/embedding_model.ckpt', timeout=180)
        r.raise_for_status();model_path.write_bytes(r.content)
    embedding = ECAPA_TDNN(input_size=80, channels=[1024,1024,1024,1024,3072], kernel_sizes=[5,3,3,3,1], dilations=[1,2,3,4,1], attention_channels=128, lin_neurons=192)
    embedding.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
    modules = {'compute_features':Fbank(n_mels=80), 'mean_var_norm':InputNormalization(norm_type='sentence', std_norm=False),
               'embedding_model':embedding, 'mean_var_norm_emb':InputNormalization(norm_type='global', std_norm=False)}
    model = EncoderClassifier(modules=modules, hparams={'sample_rate':16000}, run_opts={'device':device})
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        audio = resample_poly(audio, 16000, sr)
    def encode(line):
        clip = audio[max(0,int(line['start']*16000)):int(line['end']*16000)]
        if not len(clip):
            raise ValueError('Empty speaker interval')
        clip = np.pad(clip, (0, max(0,6400-len(clip))))[:64000]
        with torch.inference_mode():
            vector = model.encode_batch(torch.as_tensor(clip, dtype=torch.float32, device=device).unsqueeze(0)).squeeze().cpu().numpy()
        return vector / max(float(np.linalg.norm(vector)),1e-9)
    references = {}
    for a in anchors:
        if a.get('evidence_type') != 'reviewed_visual_speech_anchor':
            raise ValueError('Speaker enrollment needs an explicit reviewed speech anchor')
        references[a['speaker_id']] = [encode(interval) for interval in a['audio_intervals']]
    vectors = np.stack([encode(s) for s in segments])
    result = classify_vectors(vectors, references)
    for seg, item in zip(segments,result):
        item['index'] = seg['index']
        if seg['end'] - seg['start'] < 0.6:
            item['speaker_id'] = None
            item['speaker_status'] = 'short_utterance_review_required'
    return {'assignments':result, 'model':'speechbrain/spkrec-ecapa-voxceleb', 'input_audio':'original_audio',
            'mode':'reviewed_reference_comparison', 'independent_accuracy_verified':False,
            'embedding_vectors':vectors.tolist()}
