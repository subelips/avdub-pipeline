"""Speaker-trained WavLM embeddings; sliding-window audio turn detection."""
from __future__ import annotations


def diarize(audio, sr: int, segments: list[dict], model_id: str, work, expected_speakers: int | None = None) -> dict:
    import numpy as np
    import soundfile as sf
    import torch
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score
    from .utils import empty_cache, logger

    if model_id.startswith("speechbrain/"):
        import torchaudio
        if not hasattr(torchaudio, "list_audio_backends"):
            torchaudio.list_audio_backends = lambda: ["soundfile"]
        from speechbrain.inference.speaker import EncoderClassifier
        model = EncoderClassifier.from_hparams(source=model_id, savedir=str(work / "speaker_model"), run_opts={"device": "cuda:0"})
        extractor = None
    else:
        from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector
        extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_id)
        model = WavLMForXVector.from_pretrained(model_id).to("cuda:0").eval()
    windows = []
    duration = len(audio) / sr
    for center in np.arange(0.375, duration, 0.25):
        # Restrict to recognized speech, including short lines previously omitted.
        if not any(s["start"] - 0.1 <= center <= s["end"] + 0.1 for s in segments):
            continue
        a, b = max(0.0, center - 0.75), min(duration, center + 0.75)
        clip = audio[int(a * sr):int(b * sr)]
        if len(clip) < int(sr * 0.7) or np.sqrt(np.mean(clip ** 2)) < 0.002:
            continue
        windows.append({"center": float(center), "clip": clip})
    if not windows:
        raise RuntimeError("No speech windows available for speaker diarization")
    embeddings = []
    for start in range(0, len(windows), 8):
        batch = windows[start:start + 8]
        if extractor is None:
            length = max(len(w["clip"]) for w in batch)
            inputs = torch.as_tensor(np.stack([np.pad(w["clip"], (0, length - len(w["clip"]))) for w in batch]), dtype=torch.float32, device="cuda:0")
            lens = torch.tensor([len(w["clip"]) / length for w in batch], device="cuda:0")
            with torch.inference_mode():
                emb = torch.nn.functional.normalize(model.encode_batch(inputs, wav_lens=lens).squeeze(1), dim=-1)
        else:
            inputs = extractor([w["clip"] for w in batch], sampling_rate=sr, padding=True, return_attention_mask=True, return_tensors="pt")
            inputs = {k: v.to("cuda:0") for k, v in inputs.items()}
            with torch.inference_mode():
                emb = torch.nn.functional.normalize(model(**inputs).embeddings, dim=-1)
        embeddings.extend(emb.cpu().numpy())
    del model, extractor
    empty_cache()
    matrix = np.asarray(embeddings)
    # User supplied 3 speakers is an explicit constraint, not an accuracy claim.
    k = min(expected_speakers, len(windows)) if expected_speakers else None
    diagnostics = []
    if k is None and len(windows) >= 4:
        for candidate in range(2, min(6, len(windows) - 1) + 1):
            labs = AgglomerativeClustering(n_clusters=candidate, metric="cosine", linkage="average").fit_predict(matrix)
            diagnostics.append((float(silhouette_score(matrix, labs, metric="cosine")), candidate))
        score, k = max(diagnostics)
        if score < 0.12:
            k = 1
    k = k or 1
    labels = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(matrix) if k > 1 else np.zeros(len(windows), dtype=int)
    # Stable IDs ordered by first confident appearance, not arbitrary cluster labels.
    order = list(dict.fromkeys(labels.tolist()))
    mapping = {lab: f"SPK_{i + 1:02d}" for i, lab in enumerate(order)}
    centers = {lab: matrix[labels == lab].mean(axis=0) for lab in order}
    centers = {lab: vec / (np.linalg.norm(vec) + 1e-9) for lab, vec in centers.items()}
    smoothed = labels.copy()
    for i in range(1, len(labels) - 1):
        if windows[i + 1]["center"] - windows[i - 1]["center"] <= 0.6 and labels[i - 1] == labels[i + 1]:
            smoothed[i] = labels[i - 1]
    turns = []
    for i, (w, lab) in enumerate(zip(windows, smoothed)):
        sims = sorted([float(matrix[i] @ v) for v in centers.values()], reverse=True)
        margin = sims[0] - sims[1] if len(sims) > 1 else 0.5
        confidence = min(0.99, max(0.3, 0.5 + margin * 2))
        a, b = max(0, w["center"] - 0.125), min(duration, w["center"] + 0.125)
        sid = mapping[int(lab)]
        if turns and turns[-1]["speaker_id"] == sid and a - turns[-1]["end"] < 0.05:
            turns[-1]["end"] = round(b, 3)
            turns[-1]["confidence"] = min(turns[-1]["confidence"], round(confidence, 3))
        else:
            turns.append({"start": round(a, 3), "end": round(b, 3), "speaker_id": sid, "confidence": round(confidence, 3)})
    clusters = []
    for lab in order:
        sid = mapping[lab]
        eligible = [t for t in turns if t["speaker_id"] == sid]
        best = max(eligible, key=lambda t: min(8, t["end"] - t["start"]) * t["confidence"])
        clip = audio[int(best["start"] * sr):int(min(best["end"], best["start"] + 8) * sr)]
        # Do not repeat or pad another speaker into a reference to fake 3 seconds.
        name = f"ref_{sid}.wav"
        sf.write(str(work / name), clip, sr, subtype="PCM_16")
        clusters.append({"id": sid, "ref_wav": name, "ref_start": best["start"],
                         "duration_sec": round(len(clip) / sr, 3), "reference_quality": "short" if len(clip) / sr < 3 else "usable",
                         "embedding_window_count": int((labels == lab).sum())})
    logger.info("Speaker diarization: %d speakers, %d turns, %d windows", k, len(turns), len(windows))
    return {"turns": turns, "clusters": clusters, "model": model_id,
            "clustering_mode": "operator_constrained" if expected_speakers else "automatic",
            "automatic_count_diagnostics": diagnostics}
