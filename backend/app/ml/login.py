"""Login decision over a multi-frame sequence. Shared by the API route (api/login.py) and
scripts/attack_sim.py so both apply exactly the same rules.

Decision order (first match wins):
  NO_FACE          fewer than login_min_face_fraction of the frames contain a face
  REJECT_FAKE      max P(fake) over the most frontal frames >= t_fake
  REJECT_MISMATCH  similarity_min (worst frame with a face) < t_sim
  REJECT_LIVENESS  head-pose challenge not completed (ml/liveness.py)
  ACCEPT
Liveness is always evaluated and returned, whatever the decision.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from app.config import Settings, settings as default_settings
from app.ml.interfaces import SequenceAnalysis, most_frontal
from app.ml.liveness import LivenessConfig, evaluate_liveness
from app.ml.verifier import cosine_similarity
from app.schemas import Decision, FaceBox, LivenessResult


@dataclass
class LoginEvaluation:
    decision: Decision
    similarity: float | None
    similarity_min: float | None
    fake_probability: float | None
    liveness: LivenessResult
    frames_received: int
    frames_with_face: int
    best_frame_index: int | None
    face_box: FaceBox | None
    warnings: list[str] = field(default_factory=list)


def evaluate_login(
    seq: SequenceAnalysis,
    template: np.ndarray,
    steps: Sequence[str],
    timestamps_ms: Sequence[float] | None = None,
    cfg: Settings | None = None,
) -> LoginEvaluation:
    cfg = cfg or default_settings
    frames = seq.frames
    n = len(frames)
    with_face = [f for f in frames if f.has_face]

    liveness = evaluate_liveness(
        steps,
        [f.yaw if f.has_face else None for f in frames],
        [f.pitch if f.has_face else None for f in frames],
        seq.frame_motion,
        timestamps_ms,
        LivenessConfig.from_settings(cfg),
    )

    sims = [cosine_similarity(f.embedding, template) for f in with_face if f.embedding is not None]
    similarity = float(np.mean(sims)) if sims else None
    similarity_min = float(min(sims)) if sims else None

    best = most_frontal(frames, 1)
    best_idx = best[0] if best else None
    face_box = frames[best_idx].face_box if best_idx is not None else None

    warnings: list[str] = []
    for w in (w for f in with_face for w in f.warnings):
        if w not in warnings:
            warnings.append(w)
    if n - len(with_face):
        warnings.append(f"no face in {n - len(with_face)} of {n} frames")

    p_fake = seq.fake_probability
    if n == 0 or len(with_face) < cfg.login_min_face_fraction * n:
        decision = Decision.NO_FACE
    elif p_fake is not None and p_fake >= cfg.t_fake:
        decision = Decision.REJECT_FAKE
    elif similarity_min is None or similarity_min < cfg.t_sim:
        decision = Decision.REJECT_MISMATCH
    elif not liveness.passed:
        decision = Decision.REJECT_LIVENESS
    else:
        decision = Decision.ACCEPT

    return LoginEvaluation(
        decision=decision,
        similarity=similarity,
        similarity_min=similarity_min,
        fake_probability=p_fake,
        liveness=liveness,
        frames_received=n,
        frames_with_face=len(with_face),
        best_frame_index=best_idx,
        face_box=face_box,
        warnings=warnings,
    )
