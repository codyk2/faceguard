"""Smoke tests with the real pretrained models (slow; run with `-m models` or the full suite)."""
from __future__ import annotations

import os

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2
import numpy as np
import pytest

from app.config import settings
from app.ml.interfaces import NoFaceError
from app.ml.preprocess import MULTI_FACE_WARNING
from app.schemas import Decision

pytestmark = pytest.mark.models


def _jpg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


@pytest.fixture(scope="module")
def pipeline():
    from app.ml.pipeline import load_pipeline

    return load_pipeline()


@pytest.fixture(scope="module")
def sample_bytes():
    from insightface.data import get_image

    return _jpg(get_image("t1"))  # group photo shipped with insightface


def test_face_found_on_sample(pipeline, sample_bytes):
    fa = pipeline.analyze(sample_bytes)
    assert fa.embedding.shape == (512,) and fa.embedding.dtype == np.float32
    assert np.linalg.norm(fa.embedding) == pytest.approx(1.0, abs=1e-4)
    assert 0.0 <= fa.fake_probability <= 1.0
    assert fa.fake_label in pipeline.detector.id2label.values()
    assert fa.face_box.x2 > fa.face_box.x1 and fa.face_box.score > 0.5
    assert MULTI_FACE_WARNING in fa.warnings
    assert {"detect", "embed", "fake", "total"} <= set(fa.timings_ms)


def test_no_face_on_blank(pipeline):
    blank = _jpg(np.full((480, 640, 3), 255, np.uint8))
    with pytest.raises(NoFaceError):
        pipeline.analyze(blank)
    r = pipeline.verify(blank, np.ones(512, np.float32) / np.sqrt(512))
    assert r.decision is Decision.NO_FACE


def test_same_image_similarity_is_one(pipeline, sample_bytes):
    template = pipeline.analyze(sample_bytes).embedding
    r = pipeline.verify(sample_bytes, template)
    assert r.similarity == pytest.approx(1.0, abs=1e-4)
    assert r.decision in (Decision.ACCEPT, Decision.REJECT_FAKE)


def test_label_mapping_resolves(pipeline):
    det = pipeline.detector
    assert "fake" in det.id2label[det.fake_index].lower()
    assert "detector=" in pipeline.device and "verifier=cpu" in pipeline.device


def test_fallback_detector_label_mapping():
    from app.ml.detector import ViTFakeDetector

    det = ViTFakeDetector(settings.detector_fallback_id, device="cpu")
    assert "fake" in det.id2label[det.fake_index].lower()


# ---------------------------------------------------------------- Milestone 2: head pose
@pytest.fixture(scope="module")
def t1_crops(pipeline):
    """Single-face crops (2x upscaled) around each face of the insightface 't1' group photo."""
    from insightface.data import get_image

    im = get_image("t1")
    bboxes, _ = pipeline.preprocessor.det_model.detect(im, max_num=0, metric="default")
    crops = []
    for x1, y1, x2, y2, _s in bboxes:
        w, h = x2 - x1, y2 - y1
        c = im[max(0, int(y1 - h)):int(y2 + h), max(0, int(x1 - w)):int(x2 + w)]
        crops.append(cv2.resize(c, None, fx=2, fy=2))
    return crops


def _pose(pipeline, img):
    pre = pipeline.preprocessor
    return pre.head_pose(img, pre.detect(img))


def test_head_pose_frontal_and_flip(pipeline, t1_crops):
    poses = [_pose(pipeline, c) for c in t1_crops]
    yaws = [p[0] for p in poses]
    # the most frontal face in the photo is close to 0 deg yaw
    assert min(abs(y) for y in yaws) < 12
    # a clearly turned face: horizontal flip gives the opposite yaw sign, same pitch
    turned = [c for c, y in zip(t1_crops, yaws) if 20 < abs(y) < 45]
    assert turned
    for c in turned:
        yaw, pitch = _pose(pipeline, c)
        yaw_f, pitch_f = _pose(pipeline, cv2.flip(c, 1))
        assert np.sign(yaw) == -np.sign(yaw_f) and abs(yaw_f) > 15
        assert abs(abs(yaw) - abs(yaw_f)) < 8 and abs(pitch - pitch_f) < 8


def test_head_pose_sign_convention(pipeline, t1_crops):
    """yaw + = user's left = nose toward IMAGE RIGHT of the eye midpoint (unmirrored frame)."""
    pre = pipeline.preprocessor
    for c in t1_crops:
        f = pre.detect(c)
        yaw, _ = pre.head_pose(c, f)
        if abs(yaw) < 20:
            continue
        k = f.kps
        # nose offset from the eye midpoint along the eye axis (roll-corrected; kps[0] is
        # the image-left eye): > 0 = nose toward image right
        eye_axis = (k[1] - k[0]) / np.linalg.norm(k[1] - k[0])
        nose_dx = float(np.dot(k[2] - (k[0] + k[1]) / 2, eye_axis))
        assert np.sign(nose_dx) == np.sign(yaw)


def test_analyze_sequence(pipeline, t1_crops):
    c = t1_crops[0]
    frames = [_jpg(c), _jpg(cv2.flip(c, 1)), _jpg(c), _jpg(np.full((480, 640, 3), 255, np.uint8))]
    seq = pipeline.analyze_sequence(frames, n_fake=2)
    assert [f.has_face for f in seq.frames] == [True, True, True, False]
    # 2 most frontal frames; with the swap head loaded, the most turned frames are scored too
    # (all 3 face frames here, deduplicated).
    assert 2 <= len(seq.fake_frames) <= 3 and 0.0 <= seq.fake_probability <= 1.0
    assert seq.frame_motion is not None and seq.frame_motion > 0
    assert seq.frames[0].embedding.shape == (512,)
    static = pipeline.analyze_sequence([_jpg(c)] * 3, n_fake=1)
    assert static.frame_motion == pytest.approx(0.0, abs=1e-6)
