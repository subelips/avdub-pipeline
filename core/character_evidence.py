"""Enroll episode-local characters from reviewed introduction cards.

Names come from explicit source-frame evidence, not recognition of real people.
Audio-to-character links still require independently recorded speech anchors.
"""
from __future__ import annotations
from pathlib import Path
import json


def track_enrolled(video_path: str, work: Path, enrollments: list[dict], interval: float = 0.25) -> dict:
    import cv2
    import numpy as np
    import requests
    cv2.setNumThreads(1)
    paths = {}
    for kind, folder, name in [('detector', 'face_detection_yunet', 'face_detection_yunet_2023mar.onnx'), ('recognizer', 'face_recognition_sface', 'face_recognition_sface_2021dec.onnx')]:
        p = work / name
        if not p.exists():
            r = requests.get(f'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/{folder}/{name}', timeout=180)
            r.raise_for_status()
            p.write_bytes(r.content)
        paths[kind] = p
    detector = cv2.FaceDetectorYN.create(str(paths['detector']), '', (640, 640), 0.9, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(str(paths['recognizer']), '')
    cap = cv2.VideoCapture(video_path)
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 25)

    def detect(t):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            return [], None
        scale = min(1.0, 960 / max(frame.shape[:2]))
        frame = cv2.resize(frame, (int(frame.shape[1] * scale), int(frame.shape[0] * scale)))
        detector.setInputSize((frame.shape[1], frame.shape[0]))
        _, rows = detector.detect(frame)
        result = []
        for row in rows if rows is not None else []:
            if min(row[2:4]) < 28:
                continue
            aligned = recognizer.alignCrop(frame, row)
            v = recognizer.feature(aligned).flatten()
            v /= np.linalg.norm(v) + 1e-9
            result.append((row, aligned, v))
        return result, frame

    registry, templates = [], []
    for e in enrollments:
        if e.get('evidence_type') != 'reviewed_source_name_card' or not e.get('character_name'):
            raise ValueError('Character enrollment requires a reviewed source name card')
        detections, frame = detect(float(e['time']))
        if not detections:
            raise ValueError(f"No enrollable face for {e['face_id']}")
        # Enrollment frames are chosen with a unique, front-facing main subject.
        row, aligned, v = max(detections, key=lambda d: d[0][2] * d[0][3])
        thumbnail = e['face_id'] + '.jpg'
        cv2.imwrite(str(work / thumbnail), aligned)
        registry.append({**e, 'thumbnail': thumbnail, 'samples': 0, 'first_seen': None, 'last_seen': None,
                         'name_status': 'reviewed_source_name_card', 'tracking_status': 'seeded_embedding_heuristic'})
        templates.append(v)
    previous, timeline = {}, []
    for t in np.arange(0, duration, interval):
        detections, frame = detect(float(t))
        visible, used = [], set()
        for row, aligned, v in sorted(detections, key=lambda d: -d[0][2] * d[0][3]):
            similarities = np.asarray(templates) @ v
            order = np.argsort(-similarities)
            i = int(order[0])
            best = float(similarities[i])
            margin = best - float(similarities[order[1]]) if len(order) > 1 else 1.0
            if best < 0.363 or margin < 0.08 or i in used:
                continue
            used.add(i)
            f = registry[i]
            fid = f['face_id']
            gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY).astype('float32') / 255
            motion = 0.0
            if fid in previous and t - previous[fid][0] <= interval * 1.5:
                delta = np.abs(gray - previous[fid][1])
                motion = max(0.0, float(delta[70:105, 25:90].mean()) - 0.7 * float(delta[25:60, 25:90].mean()))
            previous[fid] = (t, gray)
            f['samples'] += 1
            f['first_seen'] = float(t) if f['first_seen'] is None else f['first_seen']
            f['last_seen'] = float(t)
            visible.append({'face_id': fid, 'bbox': [round(float(row[0])/frame.shape[1],4), round(float(row[1])/frame.shape[0],4), round(float(row[2])/frame.shape[1],4), round(float(row[3])/frame.shape[0],4)],
                            'recognition_similarity': round(best,4), 'recognition_margin': round(margin,4), 'mouth_motion': round(motion,5)})
        timeline.append({'time': round(float(t),3), 'faces': visible})
    cap.release()
    return {'face_registry': registry, 'face_timeline': timeline, 'video_duration_sec': duration}


def attach_reviewed_evidence(segments: list[dict], visual: dict, evidence: dict) -> tuple[list[dict], list[dict]]:
    """Apply explicit reviewed mappings, with confidence provenance and caveats."""
    faces = {f['face_id']: f for f in visual['face_registry']}
    mappings = evidence.get('speaker_face_anchors', [])
    registry = []
    for item in mappings:
        face = faces.get(item['face_id'])
        if not face or not item.get('audio_intervals') or item.get('evidence_type') != 'reviewed_visual_speech_anchor':
            raise ValueError('A speaker-face link needs a reviewed visual speech anchor and enrolled face')
        registry.append({'speaker_id': item['speaker_id'], 'face_id': face['face_id'], 'character_name': face['character_name'],
                         'character_name_vi': face.get('character_name_vi'), 'display_name': face.get('character_name_vi') or face['character_name'],
                         'name_status': face['name_status'], 'name_evidence': [{k:face[k] for k in ('time','text','evidence_type')}],
                         'identity_status': 'reviewed_anchor_reference', 'identity_evidence': item,
                         'identity_confidence': None, 'face_thumbnail': face['thumbnail'], 'independent_accuracy_verified': False})
    by_speaker = {r['speaker_id']: r for r in registry}
    for seg in segments:
        r = by_speaker.get(seg.get('speaker_id'), {})
        seg.update({k:r.get(k) for k in ('face_id','character_name','character_name_vi','identity_status','identity_confidence')})
        seg['visible_face_ids'] = sorted({f['face_id'] for t in visual['face_timeline'] if seg['start'] <= t['time'] <= seg['end'] for f in t['faces']})
        seg['face_visible_during_line'] = seg.get('face_id') in seg['visible_face_ids']
        candidate = by_speaker.get(seg.get('speaker_candidate'), {})
        seg['candidate_face_id'] = candidate.get('face_id')
        seg['candidate_character_name'] = candidate.get('character_name')
        seg['candidate_character_name_vi'] = candidate.get('character_name_vi')
        seg['speech_role'] = 'dialogue'
        for ann in evidence.get('speech_role_intervals', []):
            mid = (seg['start'] + seg['end']) / 2
            if ann['start'] <= mid <= ann['end']:
                seg['speech_role'] = ann['speech_role']
                seg['speech_role_evidence'] = ann
    return segments, registry
