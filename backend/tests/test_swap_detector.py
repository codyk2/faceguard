"""Swap head: combination with the ViT, frame selection and fallback (no real models)."""
from __future__ import annotations

import json
import logging

import cv2
import numpy as np
import pytest
from PIL import Image

from app.config import Settings
from app.ml.interfaces import FrameAnalysis, fake_frame_indices
from app.ml.pipeline import FaceGuardPipeline
from app.ml.preprocess import DetectedFace
from app.ml.swap_detector import SwapHead, calibrate, load_swap_head
from app.schemas import Decision, FaceBox

CFG = Settings(t_sim=0.35, t_fake=0.9, login_fake_turned_frames=2)


def _frame_png(k: int) -> bytes:
    """Frame k: every pixel = k, so stubs can tell frames apart."""
    ok, buf = cv2.imencode(".png", np.full((32, 32, 3), k, np.uint8))
    assert ok
    return buf.tobytes()


class Pre:
    """Face in every frame; yaw of frame k = YAWS[k]; fake_crop carries k in its pixels."""
    YAWS = [0.0, 5.0, 40.0, -3.0, -60.0, 1.0, 20.0]

    def detect(self, img):
        k = int(img[0, 0, 0])
        return DetectedFace(face_box=FaceBox(x1=1, y1=2, x2=30, y2=31, score=0.9),
                            kps=np.zeros((5, 2), np.float32),
                            aligned_crop=np.full((112, 112, 3), k * 10 % 255, np.uint8),
                            fake_crop=Image.new("RGB", (40, 40), (k, k, k)), warnings=[])

    def head_pose(self, img, face):
        return self.YAWS[int(img[0, 0, 0])], 0.0


class Verifier:
    name, device = "stub-arcface", "cpu"

    def __init__(self, emb):
        self.emb = emb

    def embed(self, crop):
        return self.emb


class Detector:
    """ViT stub: P(fake) per frame from p_vit; features = [frame index]."""
    name, device = "stub-vit", "cpu"

    def __init__(self, p_vit):
        self.p_vit = p_vit
        self.calls = []

    def _k(self, im):
        return int(np.asarray(im)[0, 0, 0])

    def predict(self, im):
        p = self.p_vit[self._k(im)]
        return p, "Fake" if p >= 0.5 else "Real"

    def predict_with_features(self, ims, blocks):
        ks = [self._k(im) for im in ims]
        self.calls.append(ks)
        return [self.p_vit[k] for k in ks], ["Real"] * len(ks), np.array([[k] for k in ks], float)


class FakeHead:
    """Swap head stub: P(swap) per frame index."""
    name, blocks = "stub-swap", ["cls12"]

    def __init__(self, p_swap, t_swap=0.6):
        self.p_swap, self.t_swap = p_swap, t_swap

    def score(self, feats):
        return np.array([self.p_swap[int(f[0])] for f in feats])


def _unit():
    v = np.ones(512, np.float32)
    return v / np.linalg.norm(v)


def _pipe(p_vit, head=None):
    return FaceGuardPipeline(Pre(), Verifier(_unit()), Detector(p_vit), CFG, swap_head=head)


# ------------------------------------------------------------------ calibration / combination
def test_calibrate_maps_threshold_monotonically():
    assert calibrate(0.6, 0.6, 0.9) == pytest.approx(0.9)
    assert calibrate(0.0, 0.6, 0.9) == 0.0 and calibrate(1.0, 0.6, 0.9) == pytest.approx(1.0)
    xs = np.linspace(0, 1, 101)
    ys = [calibrate(x, 0.6, 0.9) for x in xs]
    assert all(b >= a for a, b in zip(ys, ys[1:]))
    assert all((y >= 0.9) == (x >= 0.6) for x, y in zip(xs, ys))


def test_verify_without_head_is_unchanged():
    p = _pipe([0.3] * 7)
    r = p.verify(_frame_png(0), _unit())
    assert r.decision is Decision.ACCEPT and r.fake_probability == pytest.approx(0.3)
    assert p.detector.calls == []          # old predict() path only
    assert p.detector_name == "stub-vit"


@pytest.mark.parametrize("p_vit, p_swap, expected", [
    (0.10, 0.10, Decision.ACCEPT),
    (0.10, 0.59, Decision.ACCEPT),         # swap just under t_swap 0.6
    (0.10, 0.60, Decision.REJECT_FAKE),    # swap head alone fires
    (0.95, 0.00, Decision.REJECT_FAKE),    # ViT alone fires
])
def test_verify_with_head_rejects_if_either_fires(p_vit, p_swap, expected):
    p = _pipe([p_vit] * 7, FakeHead([p_swap] * 7))
    r = p.verify(_frame_png(0), _unit())
    assert r.decision is expected
    assert r.fake_probability == pytest.approx(max(p_vit, calibrate(p_swap, 0.6, 0.9)))
    assert "stub-swap" in p.detector_name


# ------------------------------------------------------------------ login frame selection
def test_fake_frame_indices_frontal_then_turned():
    frames = [FrameAnalysis(index=i, has_face=True, yaw=y, pitch=0.0) for i, y in enumerate(Pre.YAWS)]
    frames.append(FrameAnalysis(index=7, has_face=False))
    assert fake_frame_indices(frames, 3) == [0, 5, 3]
    assert fake_frame_indices(frames, 3, 2) == [0, 5, 3, 4, 2]
    assert fake_frame_indices(frames, 3, 99) == [0, 5, 3, 4, 2, 6, 1]


def test_sequence_without_head_scores_only_frontal():
    p_vit = [0.1] * 7
    p_vit[4] = 0.95                         # a turned frame the ViT would flag: not looked at
    seq = _pipe(p_vit).analyze_sequence([_frame_png(k) for k in range(7)], 3)
    assert sorted(seq.fake_frames) == [0, 3, 5]
    assert seq.fake_probability == pytest.approx(0.1)


def test_sequence_with_head_adds_turned_frames():
    p_swap = [0.05] * 7
    p_swap[4] = 0.8                         # swap artefacts on the most turned frame
    p = _pipe([0.1] * 7, FakeHead(p_swap))
    seq = p.analyze_sequence([_frame_png(k) for k in range(7)], 3)
    assert seq.fake_frames == [0, 5, 3, 4, 2]
    assert p.detector.calls == [[0, 5, 3, 4, 2]]   # one batched ViT pass
    assert seq.fake_probability == pytest.approx(calibrate(0.8, 0.6, 0.9))
    assert seq.fake_probability >= CFG.t_fake
    assert seq.frames[4].fake_probability == pytest.approx(seq.fake_probability)
    assert seq.frames[1].fake_probability is None  # not scored


# ------------------------------------------------------------------ artifact loading / fallback
def _write_head(d, dim=4, t_swap=0.7):
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "swap_head.npz", w=np.ones(dim), b=np.float64(-1.0), mu=np.zeros(dim), sigma=np.ones(dim))
    (d / "meta.json").write_text(json.dumps({"blocks_used": ["cls12"], "t_swap": t_swap}))


def test_load_valid_head_scores_logistic(tmp_path):
    _write_head(tmp_path / "h")
    h = load_swap_head(True, tmp_path / "h")
    assert isinstance(h, SwapHead) and h.t_swap == 0.7 and h.blocks == ["cls12"]
    s = h.score(np.array([[0.25, 0.25, 0.25, 0.25], [0, 0, 0, 0]]))
    assert s[0] == pytest.approx(0.5) and s[1] == pytest.approx(1 / (1 + np.e))


def test_disabled_or_missing_or_corrupt_head_falls_back(tmp_path, caplog):
    _write_head(tmp_path / "ok")
    assert load_swap_head(False, tmp_path / "ok") is None
    with caplog.at_level(logging.WARNING):
        assert load_swap_head(True, tmp_path / "missing") is None
    assert "missing" in caplog.text
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "swap_head.npz").write_bytes(b"not an npz")
    (bad / "meta.json").write_text("{}")
    with caplog.at_level(logging.WARNING):
        assert load_swap_head(True, bad) is None
    assert "unreadable" in caplog.text
