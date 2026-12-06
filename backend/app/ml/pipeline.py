"""FaceGuard ML pipeline: one detection pass feeds both ArcFace and the ViT detector.

`load_pipeline()` is the only entry point the API layer should use. The class takes
its three components by injection so tests can pass lightweight stubs.
"""
from __future__ import annotations

import time

import numpy as np

from app.config import Settings, settings as default_settings
from app.ml.interfaces import (
    FaceAnalysis,
    FrameAnalysis,
    NoFaceError,
    SequenceAnalysis,
    VerifyResult,
    most_frontal,
)
from app.schemas import Decision


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 2)


def decide(similarity: float, fake_probability: float, cfg: Settings) -> Decision:
    """Decision table (DESIGN.md section 2). REJECT_FAKE is checked first."""
    if fake_probability >= cfg.t_fake:
        return Decision.REJECT_FAKE
    if similarity < cfg.t_sim:
        return Decision.REJECT_MISMATCH
    return Decision.ACCEPT


class FaceGuardPipeline:
    def __init__(self, preprocessor, verifier, detector, cfg: Settings | None = None):
        self.cfg = cfg or default_settings
        self.preprocessor = preprocessor
        self.verifier = verifier
        self.detector = detector
        self.verifier_name: str = getattr(verifier, "name", type(verifier).__name__)
        self.detector_name: str = getattr(detector, "name", type(detector).__name__)
        self.sequence_workers: int = 2  # 16 frames 640x480: ~3.0 s serial, ~2.2 s with 2-4 workers
        self.device: str = (
            f"verifier={getattr(verifier, 'device', 'cpu')}, "
            f"detector={getattr(detector, 'device', 'cpu')}"
        )

    def analyze(self, image_bytes: bytes) -> FaceAnalysis:
        from app.ml.preprocess import decode_image

        t_total = time.perf_counter()
        t0 = time.perf_counter()
        img = decode_image(image_bytes)            # ValueError on bad bytes
        face = self.preprocessor.detect(img)       # NoFaceError if none / too small
        t_detect = _ms(t0)

        t0 = time.perf_counter()
        embedding = self.verifier.embed(face.aligned_crop)
        t_embed = _ms(t0)

        t0 = time.perf_counter()
        p_fake, label = self.detector.predict(face.fake_crop)
        t_fake = _ms(t0)

        return FaceAnalysis(
            embedding=embedding,
            fake_probability=float(p_fake),
            fake_label=label,
            face_box=face.face_box,
            warnings=list(face.warnings),
            timings_ms={"detect": t_detect, "embed": t_embed, "fake": t_fake,
                        "total": _ms(t_total)},
        )

    def verify(self, image_bytes: bytes, template: np.ndarray) -> VerifyResult:
        from app.ml.verifier import cosine_similarity

        t_total = time.perf_counter()
        try:
            fa = self.analyze(image_bytes)
        except NoFaceError as e:
            return VerifyResult(
                decision=Decision.NO_FACE, similarity=None, fake_probability=None,
                face_box=None, warnings=[str(e)] if str(e) else [],
                timings_ms={"total": _ms(t_total)},
            )
        similarity = cosine_similarity(fa.embedding, template)
        timings = dict(fa.timings_ms)
        timings["total"] = _ms(t_total)
        return VerifyResult(
            decision=decide(similarity, fa.fake_probability, self.cfg),
            similarity=similarity,
            fake_probability=fa.fake_probability,
            face_box=fa.face_box,
            warnings=fa.warnings,
            timings_ms=timings,
        )

    def _analyze_frame(self, i: int, data: bytes):
        """decode + detect + embed + pose for one frame -> (FrameAnalysis, aligned, fake_crop, t)."""
        from app.ml.preprocess import decode_image

        try:
            img = decode_image(data)
        except ValueError as e:
            raise ValueError(f"frame {i}: {e}") from e
        t = {"detect": 0.0, "embed": 0.0, "pose": 0.0}
        t0 = time.perf_counter()
        try:
            face = self.preprocessor.detect(img)
        except NoFaceError as e:
            t["detect"] = time.perf_counter() - t0
            return FrameAnalysis(index=i, has_face=False, warnings=[str(e)]), None, None, t
        t["detect"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        emb = self.verifier.embed(face.aligned_crop)
        t["embed"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        yaw, pitch = self.preprocessor.head_pose(img, face)
        t["pose"] = time.perf_counter() - t0
        fa = FrameAnalysis(index=i, has_face=True, embedding=emb, yaw=yaw, pitch=pitch,
                           face_box=face.face_box, warnings=list(face.warnings))
        return fa, face.aligned_crop, face.fake_crop, t

    def analyze_sequence(self, frames: list[bytes], n_fake: int = 3) -> SequenceAnalysis:
        """Per-frame work runs on a small thread pool (ONNX Runtime releases the GIL);
        the ViT runs only on the n_fake most frontal frames."""
        from concurrent.futures import ThreadPoolExecutor

        from app.ml.liveness import frame_motion

        t_total = time.perf_counter()
        with ThreadPoolExecutor(max_workers=self.sequence_workers) as ex:
            results = list(ex.map(self._analyze_frame, range(len(frames)), frames))
        out = [r[0] for r in results]
        crops = [r[1] for r in results]
        fake_crops = {r[0].index: r[2] for r in results if r[0].has_face}
        sums = {k: round(sum(r[3][k] for r in results) * 1000, 2) for k in ("detect", "embed", "pose")}
        t_frames = _ms(t_total)

        t0 = time.perf_counter()
        idx = most_frontal(out, n_fake)
        probs = []
        for i in idx:
            p, _label = self.detector.predict(fake_crops[i])
            out[i].fake_probability = float(p)
            probs.append(float(p))
        t_fake = _ms(t0)

        return SequenceAnalysis(
            frames=out,
            fake_probability=max(probs) if probs else None,
            fake_frames=idx,
            frame_motion=frame_motion(crops),
            # detect/embed/pose are summed CPU-side across worker threads; frames = wall time
            timings_ms={**sums, "frames": t_frames, "fake": t_fake, "total": _ms(t_total)},
        )

def load_pipeline(detector_model_id: str | None = None, cfg: Settings | None = None) -> FaceGuardPipeline:
    """Load InsightFace (CPU, ONNX Runtime) and the ViT detector (MPS if available)."""
    from app.ml.detector import ViTFakeDetector
    from app.ml.preprocess import FacePreprocessor
    from app.ml.verifier import ArcFaceVerifier

    cfg = cfg or default_settings
    pre = FacePreprocessor(cfg)
    verifier = ArcFaceVerifier(pre.rec_model, device=pre.device)
    detector = ViTFakeDetector(detector_model_id or cfg.detector_model_id)
    return FaceGuardPipeline(pre, verifier, detector, cfg)
