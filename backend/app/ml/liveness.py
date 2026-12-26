"""Active liveness: did the face follow the random head-pose challenge?

Pure, model-free logic (unit-tested in tests/test_liveness.py). Inputs are per-frame head
pose (from FacePreprocessor.head_pose, None = no face in that frame) and the passive
frame-motion score; output is the LivenessResult fields from schemas.py.

Sign convention (contract): yaw + = the user turned their head to THEIR left;
pitch + = looking up.

Rules, checked in this order (the first failure becomes `reason`):
  1. at least one frame with a face;
  2. anti-static: frame_motion (mean abs grey-level change between consecutive aligned
     face crops) must be >= min_motion, else "frames are static (photo?)";
  3. timestamps (if given; the login API always passes its own) must be non-decreasing;
  4. must start frontal: a frame among the first `frontal_frames` with |yaw| < frontal_deg;
  5. each step reached IN ORDER, each at a frame index strictly after the previous step's
     (the first step after the frontal frame): turn_left yaw >= +T_yaw, turn_right
     yaw <= -T_yaw, look_up pitch >= +T_pitch, look_down pitch <= -T_pitch. A pitch step
     only counts on a frame with |yaw| <= pitch_max_yaw_deg (if set): at extreme yaw
     (+-60-85 deg) the pose estimate reports a large spurious pitch, so a head TURN would
     otherwise also satisfy "look up" (seen in a real head-turn video, report/liveness_hardening.md);
  6. timing (when timestamps are given): step k must be reached while its prompt is on
     screen, i.e. at t in [hold + k*step - early, hold + (k+1)*step + late] seconds after the
     first frame. A replayed recording has its own fixed timing, so it must match both the
     random order AND the moment each prompt is shown.

Challenge design (random_steps): `challenge_steps` distinct steps (default 2), at least one
of them a yaw turn (yaw is the most reliable pose angle from a webcam), in random order.
With 4 possible steps that is 10 orderings for 2 steps and 24 for 3 or 4 steps
(n_challenges). A replayed recording that contains a fixed sequence of moves can only
match the challenges whose order it happens to contain.
"""
from __future__ import annotations

import random
import secrets
from dataclasses import dataclass
from itertools import permutations
from typing import Sequence, get_args

import numpy as np

from app.config import Settings, settings as default_settings
from app.schemas import ChallengeStep, LivenessResult, LivenessStep

ALL_STEPS: tuple[str, ...] = get_args(ChallengeStep)
YAW_STEPS = ("turn_left", "turn_right")


def all_challenges(n: int) -> tuple[tuple[str, ...], ...]:
    """Every valid challenge of n steps: distinct steps, at least one yaw turn."""
    if not 1 <= n <= len(ALL_STEPS):
        raise ValueError(f"challenge steps must be 1-{len(ALL_STEPS)}, got {n}")
    return tuple(c for c in permutations(ALL_STEPS, n) if set(c) & set(YAW_STEPS))


def n_challenges(n: int) -> int:
    return len(all_challenges(n))


# All ordered pairs of distinct steps that contain at least one yaw turn (2-step design).
CHALLENGE_PAIRS: tuple[tuple[str, ...], ...] = all_challenges(2)

REASON_NO_FACE = "no face in any frame"
REASON_STATIC = "frames are static (photo?)"
REASON_TIMESTAMPS = "timestamps are not in capture order"
REASON_NOT_FRONTAL = "did not start facing the camera"
REASON_ORDER = "steps completed out of order"
REASON_TIMING = "step {k} ({step}) not done while its prompt was shown"


def random_steps(rng: random.Random | None = None, n: int | None = None) -> list[str]:
    """n distinct steps (>= 1 yaw turn) in random order, uniformly over all_challenges(n).
    n defaults to settings.challenge_steps. Uses a CSPRNG by default."""
    rng = rng or secrets.SystemRandom()
    n = default_settings.challenge_steps if n is None else n
    return list(rng.choice(all_challenges(n)))


@dataclass(frozen=True)
class LivenessConfig:
    yaw_deg: float = 20.0
    pitch_deg: float = 15.0
    frontal_deg: float = 12.0
    frontal_frames: int = 3
    min_motion: float = 1.5
    hold_s: float = 1.0           # look-straight phase before step 1
    step_s: float = 1.8           # time each step prompt is shown
    window_early_s: float = 0.3   # accept a step this much before its prompt starts
    window_late_s: float = 0.8    # ... and this much after it ends (reaction / upload lag)
    pitch_max_yaw_deg: float | None = 25.0  # pitch steps only count at |yaw| <= this (None = off)

    @classmethod
    def from_settings(cls, cfg: Settings | None = None) -> "LivenessConfig":
        cfg = cfg or default_settings
        return cls(
            yaw_deg=cfg.liveness_yaw_deg,
            pitch_deg=cfg.liveness_pitch_deg,
            frontal_deg=cfg.liveness_frontal_deg,
            frontal_frames=cfg.liveness_frontal_frames,
            min_motion=cfg.liveness_min_motion,
            hold_s=cfg.challenge_hold_frontal_s,
            step_s=cfg.challenge_step_seconds,
            window_early_s=cfg.liveness_window_early_s,
            window_late_s=cfg.liveness_window_late_s,
            pitch_max_yaw_deg=cfg.liveness_pitch_max_yaw_deg,
        )


def _signed_angle(step: str, yaw: float | None, pitch: float | None) -> float | None:
    """Angle measured in the step's direction (positive = toward completing it)."""
    if step == "turn_left":
        return yaw
    if step == "turn_right":
        return None if yaw is None else -yaw
    if step == "look_up":
        return pitch
    if step == "look_down":
        return None if pitch is None else -pitch
    raise ValueError(f"unknown step {step!r}")


def frame_motion(crops: Sequence[np.ndarray | None]) -> float | None:
    """Mean abs grey-level difference between consecutive face crops (0-255).

    `crops` are aligned 112x112 crops (BGR or grey) in capture order; None (no face) is
    skipped, so consecutive means consecutive frames that had a face. None if < 2 crops.
    """
    grey = []
    for c in crops:
        if c is None:
            continue
        a = np.asarray(c, dtype=np.float32)
        if a.ndim == 3:  # BGR -> grey (ITU-R 601 weights, same as cv2)
            a = a[..., 0] * 0.114 + a[..., 1] * 0.587 + a[..., 2] * 0.299
        grey.append(a)
    if len(grey) < 2:
        return None
    return float(np.mean([np.mean(np.abs(b - a)) for a, b in zip(grey, grey[1:])]))


def evaluate_liveness(
    steps: Sequence[str],
    yaw: Sequence[float | None],
    pitch: Sequence[float | None],
    motion: float | None,
    timestamps_ms: Sequence[float] | None = None,
    cfg: LivenessConfig | None = None,
) -> LivenessResult:
    cfg = cfg or LivenessConfig.from_settings()
    if len(yaw) != len(pitch):
        raise ValueError("yaw and pitch must have one entry per frame")
    n = len(yaw)
    if timestamps_ms is not None and len(timestamps_ms) != n:
        raise ValueError("timestamps_ms must have one entry per frame")
    yaw_l = [None if v is None else float(v) for v in yaw]
    pitch_l = [None if v is None else float(v) for v in pitch]

    # 4. frontal start
    frontal_idx = next(
        (i for i in range(min(cfg.frontal_frames, n))
         if yaw_l[i] is not None and abs(yaw_l[i]) < cfg.frontal_deg),
        None,
    )
    started_frontal = frontal_idx is not None

    ts_s = (
        [float(t) / 1000.0 for t in timestamps_ms]
        if timestamps_ms is not None else None
    )

    def in_window(i: int, k: int) -> bool:
        if ts_s is None:
            return True
        lo = cfg.hold_s + k * cfg.step_s - cfg.window_early_s
        hi = cfg.hold_s + (k + 1) * cfg.step_s + cfg.window_late_s
        return lo <= ts_s[i] <= hi

    # 5./6. steps in order, each within its prompt window
    thresholds = {s: (cfg.yaw_deg if s in YAW_STEPS else cfg.pitch_deg) for s in steps}
    results: list[LivenessStep] = []
    step_reason: str | None = None
    cursor = frontal_idx if frontal_idx is not None else -1
    for k, step in enumerate(steps):
        angles = [_signed_angle(step, yaw_l[i], pitch_l[i]) for i in range(n)]
        seen = [a for a in angles if a is not None]
        peak = max(seen) if seen else None
        peak_deg = None if peak is None else (peak if step in ("turn_left", "look_up") else -peak)
        gate = None if step in YAW_STEPS else cfg.pitch_max_yaw_deg
        reached = [
            a is not None and a >= thresholds[step]
            and (gate is None or (y is not None and abs(y) <= gate))
            for a, y in zip(angles, yaw_l)
        ]
        hit = next((i for i in range(cursor + 1, n) if reached[i] and in_window(i, k)), None)
        if hit is not None:
            cursor = hit
            results.append(LivenessStep(step=step, passed=True, frame_index=hit, peak_deg=peak_deg))
            continue
        # not reached after the previous step: was it reached earlier (wrong order)?
        earlier = next((i for i in range(n) if reached[i]), None)
        results.append(LivenessStep(step=step, passed=False, frame_index=earlier, peak_deg=peak_deg))
        late_or_early = next((i for i in range(cursor + 1, n) if reached[i]), None)
        if step_reason is None:
            if late_or_early is not None:
                step_reason = REASON_TIMING.format(k=k + 1, step=step)
            elif earlier is not None:
                step_reason = REASON_ORDER
            else:
                step_reason = f"step {k + 1} ({step}) not completed"

    # first failing rule wins
    reason: str | None = None
    if all(v is None for v in yaw_l):
        reason = REASON_NO_FACE
    elif motion is not None and motion < cfg.min_motion:
        reason = REASON_STATIC
    elif timestamps_ms is not None and any(b < a for a, b in zip(timestamps_ms, timestamps_ms[1:])):
        reason = REASON_TIMESTAMPS
    elif not started_frontal:
        reason = REASON_NOT_FRONTAL
    elif step_reason is not None:
        reason = step_reason

    return LivenessResult(
        passed=reason is None,
        reason=reason,
        started_frontal=started_frontal,
        steps=results,
        yaw=[None if v is None else round(v, 2) for v in yaw_l],
        pitch=[None if v is None else round(v, 2) for v in pitch_l],
        frame_motion=None if motion is None else round(float(motion), 3),
        yaw_threshold_deg=cfg.yaw_deg,
        pitch_threshold_deg=cfg.pitch_deg,
    )
