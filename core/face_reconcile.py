"""Reconcile fragmented episode-local face tracks using SFace templates.

Never merge consistently co-visible tracks. Thresholds are similarity heuristics,
not calibrated identity probabilities, and ambiguous speaker links remain null.
"""
from collections import Counter, defaultdict


def reconcile(visual: dict, work, assets_base: str) -> dict:
    import cv2
    import numpy as np
    import requests
    from .utils import logger

    model = work / "sface.onnx"
    if not model.exists():
        r = requests.get("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx", timeout=180)
        r.raise_for_status()
        model.write_bytes(r.content)
    encoder = cv2.FaceRecognizerSF.create(str(model), "")
    faces = visual["face_registry"]
    embeddings = []
    for f in faces:
        p = work / f["thumbnail"]
        if not p.exists():
            r = requests.get(assets_base + "/" + f["thumbnail"], timeout=60)
            r.raise_for_status()
            p.write_bytes(r.content)
        feature = encoder.feature(cv2.imread(str(p))).flatten()
        embeddings.append(feature / (np.linalg.norm(feature) + 1e-9))
    if not embeddings:
        return visual
    matrix = np.stack(embeddings) @ np.stack(embeddings).T
    parent = list(range(len(faces)))
    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    co_visible = Counter()
    for t in visual["face_timeline"]:
        ids = sorted(set(f["face_id"] for f in t["faces"]))
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                co_visible[(a, b)] += 1
    proposals = sorted(((float(matrix[i, j]), i, j) for i in range(len(faces)) for j in range(i)), reverse=True)
    for score, i, j in proposals:
        if score < 0.363:
            break
        a, b = root(i), root(j)
        if a == b:
            continue
        members_a = [n for n in range(len(faces)) if root(n) == a]
        members_b = [n for n in range(len(faces)) if root(n) == b]
        if any(co_visible[tuple(sorted((faces[x]["face_id"], faces[y]["face_id"])))] >= 4 for x in members_a for y in members_b):
            continue
        # Avoid transitive chains joining otherwise dissimilar people.
        if np.mean([matrix[x, y] for x in members_a for y in members_b]) < 0.363:
            continue
        parent[max(a, b)] = min(a, b)
    grouped = defaultdict(list)
    for i, f in enumerate(faces):
        grouped[root(i)].append(f)
    new_faces, aliases = [], {}
    for group in grouped.values():
        representative = max(group, key=lambda f: f["samples"])
        fid = representative["face_id"]
        new_faces.append({**representative, "track_aliases": [f["face_id"] for f in group],
                          "samples": sum(f["samples"] for f in group),
                          "first_seen": min(f["first_seen"] for f in group),
                          "last_seen": max(f["last_seen"] for f in group),
                          "reconciliation_status": "embedding_heuristic"})
        for f in group:
            aliases[f["face_id"]] = fid
    for t in visual["face_timeline"]:
        unique = {}
        for f in t["faces"]:
            f["face_id"] = aliases[f["face_id"]]
            prior = unique.get(f["face_id"])
            if prior is None or f["mouth_motion"] > prior["mouth_motion"]:
                unique[f["face_id"]] = f
        t["faces"] = list(unique.values())
    visual["face_registry"] = sorted(new_faces, key=lambda f: f["first_seen"])
    # Registration numbers and menu text are not story time/location labels.
    registration = [c for c in visual["ocr_timeline"] if "剧备" in c["text"] or "412924" in c["text"]]
    for cue in visual["ocr_timeline"]:
        same_card = any(abs(cue["start"] - c["start"]) < 2 and abs(cue["bbox"][1] - c["bbox"][1]) < 0.08 for c in registration)
        if same_card or cue["text"] == "百度":
            cue["category"] = "watermark"
            cue["category_status"] = "registration_or_platform_overlay"
    logger.info("Face track reconciliation: %d -> %d identities", len(faces), len(new_faces))
    return visual
