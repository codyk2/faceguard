"""Internal contract between ML core (ml/) and the API layer (api/, main.py).

The API layer depends ONLY on the names in this file. ml/pipeline.py provides
`load_pipeline() -> Pipeline`; tests use a fake that satisfies the same Protocol.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from app.schemas import Decision, FaceBox


class NoFaceError(Exception):
    """Raised when no usable face is found (none detected, or too small)."""


@dataclass
class FaceAnalysis:
    embedding: np.ndarray          # shape (512,), L2-normalised float32
    fake_probability: float        # P(fake) in [0, 1]
    fake_label: str                # label name from model.config.id2label
    face_box: FaceBox
    warnings: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass
class VerifyResult:
    decision: Decision
    similarity: float | None
    fake_probability: float | None
    face_box: FaceBox | None
    warnings: list[str]
    timings_ms: dict[str, float]


@dataclass
class FrameAnalysis:
    """One frame of a login sequence. has_face=False -> embedding/pose/box are None."""
    index: int
    has_face: bool
    embedding: np.ndarray | None = None       # (512,) L2-normalised
    yaw: float | None = None                  # degrees, + = user's left
    pitch: float | None = None                # degrees, + = looking up
    face_box: FaceBox | None = None
    fake_probability: float | None = None     # only set on the frames the ViT was run on
    warnings: list[str] = field(default_factory=list)


@dataclass
class SequenceAnalysis:
    frames: list[FrameAnalysis]
    fake_probability: float | None            # max P(fake) over `fake_frames`
    fake_frames: list[int]                    # indices the ViT was run on (most frontal [+ most turned])
    frame_motion: float | None                # see ml/liveness.frame_motion
    timings_ms: dict[str, float] = field(default_factory=dict)


def most_frontal(frames: list[FrameAnalysis], k: int) -> list[int]:
    """Indices of the k frames with a face closest to frontal (smallest |(yaw, pitch)|)."""
    cands = [f for f in frames if f.has_face and f.yaw is not None]
    cands.sort(key=lambda f: (f.yaw ** 2 + (f.pitch or 0.0) ** 2, f.index))
    return [f.index for f in cands[:k]]


def fake_frame_indices(frames: list[FrameAnalysis], n_frontal: int, n_turned: int = 0) -> list[int]:
    """The n_frontal most frontal frames, then up to n_turned of the remaining frames with
    the largest head rotation (sqrt(yaw^2 + pitch^2)), in that order, no duplicates."""
    idx = most_frontal(frames, n_frontal)
    if n_turned > 0:
        rest = [f for f in frames if f.has_face and f.yaw is not None and f.index not in idx]
        rest.sort(key=lambda f: (-(f.yaw ** 2 + (f.pitch or 0.0) ** 2), f.index))
        idx += [f.index for f in rest[:n_turned]]
    return idx


class Pipeline(Protocol):
    device: str
    verifier_name: str
    detector_name: str

    def analyze(self, image_bytes: bytes) -> FaceAnalysis:
        """Decode, detect once, embed + score fake. Raises NoFaceError / ValueError(bad image)."""

    def verify(self, image_bytes: bytes, template: np.ndarray) -> VerifyResult:
        """Full decision against an enrolled template. Never raises NoFaceError (returns NO_FACE)."""

    def analyze_sequence(self, frames: list[bytes], n_fake: int = 3) -> SequenceAnalysis:
        """Login: detect + embed + head pose on every frame, fake score on the n_fake most
        frontal ones. Frames without a face are has_face=False (no exception). Raises
        ValueError(f"frame {i}: ...") if a frame cannot be decoded."""


def make_template(embeddings: list[np.ndarray]) -> np.ndarray:
    """Mean of L2-normalised embeddings, re-normalised."""
    m = np.mean([e / np.linalg.norm(e) for e in embeddings], axis=0)
    return (m / np.linalg.norm(m)).astype(np.float32)
