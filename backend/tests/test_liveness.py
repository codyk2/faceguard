"""Pure-logic tests for app/ml/liveness.py (no models)."""
from __future__ import annotations

import random

import numpy as np
import pytest

from app.config import settings
from app.ml.liveness import (
    CHALLENGE_PAIRS,
    REASON_NO_FACE,
    REASON_NOT_FRONTAL,
    REASON_ORDER,
    REASON_STATIC,
    REASON_TIMESTAMPS,
    LivenessConfig,
    all_challenges,
    evaluate_liveness,
    frame_motion,
    n_challenges,
    random_steps,
)

CFG = LivenessConfig(yaw_deg=20, pitch_deg=15, frontal_deg=12, frontal_frames=3, min_motion=1.5)
MOVING = 8.0


def run(steps, yaw, pitch=None, motion=MOVING, ts=None):
    pitch = pitch if pitch is not None else [0.0 if y is not None else None for y in yaw]
    return evaluate_liveness(steps, yaw, pitch, motion, ts, CFG)


def test_pass_left_then_right():
    r = run(["turn_left", "turn_right"], [0, 2, 10, 25, 30, 5, -10, -28, -5])
    assert r.passed and r.reason is None and r.started_frontal
    assert [s.passed for s in r.steps] == [True, True]
    assert r.steps[0].frame_index == 3 and r.steps[1].frame_index == 7
    assert r.steps[0].peak_deg == 30 and r.steps[1].peak_deg == -28
    assert r.yaw_threshold_deg == 20 and r.pitch_threshold_deg == 15


def test_pass_with_pitch_step():
    yaw = [0, 0, 22, 0, 0, 0]
    pitch = [0, 0, 0, 0, -18, 0]
    r = run(["turn_left", "look_down"], yaw, pitch)
    assert r.passed, r.reason
    assert r.steps[1].frame_index == 4 and r.steps[1].peak_deg == -18


def test_wrong_order():
    # user turned right first, then left; challenge asked left then right
    r = run(["turn_left", "turn_right"], [0, -25, -30, 0, 25, 30, 0])
    assert not r.passed and r.reason == REASON_ORDER
    assert r.steps[0].passed is True
    assert r.steps[1].passed is False and r.steps[1].frame_index == 1  # reached, but too early


def test_never_frontal():
    r = run(["turn_left", "turn_right"], [30, 28, 25, 22, -25, -30])
    assert not r.passed and r.reason == REASON_NOT_FRONTAL and not r.started_frontal


def test_frontal_must_be_in_first_frames():
    r = run(["turn_left", "turn_right"], [30, 30, 30, 0, 25, -25])
    assert r.reason == REASON_NOT_FRONTAL


def test_missing_second_step():
    r = run(["turn_right", "look_up"], [0, -10, -25, -5, 0], [0, 0, 0, 5, 10])
    assert not r.passed and r.reason == "step 2 (look_up) not completed"
    assert r.steps[1].frame_index is None and r.steps[1].peak_deg == 10


def test_missing_first_step():
    r = run(["turn_left", "turn_right"], [0, 5, 15, 0, -25])
    assert r.reason == "step 1 (turn_left) not completed"


def test_static_frames():
    r = run(["turn_left", "turn_right"], [0, 25, -25], motion=0.3)
    assert not r.passed and r.reason == REASON_STATIC


def test_no_face_frames_are_skipped():
    r = run(["turn_left", "turn_right"], [None, 0, None, 25, None, None, -25, None])
    assert r.passed, r.reason
    assert r.yaw[0] is None and r.pitch[0] is None
    assert r.steps[0].frame_index == 3 and r.steps[1].frame_index == 6


def test_all_frames_without_face():
    r = run(["turn_left", "turn_right"], [None, None, None], motion=None)
    assert not r.passed and r.reason == REASON_NO_FACE and not r.started_frontal
    assert all(s.peak_deg is None and not s.passed for s in r.steps)


def test_frontal_frame_does_not_count_as_step():
    # the step must happen after the frontal frame, so a frontal frame cannot be reused
    r = run(["turn_left", "turn_right"], [0, 25, -25])
    assert r.passed
    assert r.steps[0].frame_index == 1


def test_timestamps_out_of_order():
    r = run(["turn_left", "turn_right"], [0, 25, -25], ts=[0, 500, 250])
    assert r.reason == REASON_TIMESTAMPS


def test_frame_motion():
    a = np.zeros((112, 112, 3), np.uint8)
    b = np.full((112, 112, 3), 10, np.uint8)
    assert frame_motion([a, a, a]) == 0.0
    assert frame_motion([a, None, b]) == pytest.approx(10.0, abs=0.01)
    assert frame_motion([a]) is None and frame_motion([None, None]) is None


def test_random_steps():
    assert len(CHALLENGE_PAIRS) == 10
    seen = set()
    rng = random.Random(0)
    for _ in range(500):
        s = random_steps(rng, n=2)
        assert len(s) == 2 and s[0] != s[1]
        assert {"turn_left", "turn_right"} & set(s)
        seen.add(tuple(s))
    assert seen == set(CHALLENGE_PAIRS)
    assert len(random_steps()) == settings.challenge_steps  # default: CSPRNG, configured n


def test_challenge_counts():
    # 4 steps, distinct, >= 1 yaw turn: 12 - 2 (up/down pairs) = 10; every 3- or 4-step
    # ordering of 4 steps contains a yaw turn: 4P3 = 24, 4! = 24
    assert n_challenges(2) == 10 and n_challenges(3) == 24 and n_challenges(4) == 24
    assert n_challenges(1) == 2
    with pytest.raises(ValueError):
        all_challenges(5)


def test_random_steps_three():
    rng = random.Random(1)
    seen = set()
    for _ in range(2000):
        s = random_steps(rng, n=3)
        assert len(s) == 3 and len(set(s)) == 3
        assert {"turn_left", "turn_right"} & set(s)
        seen.add(tuple(s))
    assert seen == set(all_challenges(3)) and len(seen) == 24


# ---- timing windows: step k must happen while its prompt is shown
# Default windows (hold 1.0 s, step 1.8 s, -0.3/+0.8 s): step 1 in [0.7, 3.6] s, step 2 in [2.5, 5.4] s.
def _ts(n, every_ms=250):
    return [i * every_ms for i in range(n)]


def test_timing_pass_when_steps_follow_prompts():
    # 20 frames @250 ms: left peaks ~1.5-2 s (step 1 window), right ~3.5-4 s (step 2 window)
    yaw = [0, 0, 0, 0, 5, 15, 25, 30, 25, 10, 0, -5, -15, -25, -30, -25, -10, 0, 0, 0]
    r = run(["turn_left", "turn_right"], yaw, ts=_ts(len(yaw)))
    assert r.passed, r.reason


def test_timing_rejects_steps_done_too_early():
    # A replay doing both turns within the first ~2 s: right turn lands in step 1's window
    yaw = [0, 0, 25, 30, 0, -25, -30, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    r = run(["turn_left", "turn_right"], yaw, ts=_ts(len(yaw), every_ms=250))
    assert not r.passed
    assert r.reason == "step 2 (turn_right) not done while its prompt was shown"


def test_timing_rejects_second_step_too_late():
    yaw = [0] * 6 + [25] * 3 + [0] * 13 + [-25] * 2   # right turn at ~5.5 s, after step 2's window
    r = run(["turn_left", "turn_right"], yaw, ts=_ts(len(yaw)))
    assert not r.passed and "step 2 (turn_right)" in r.reason and "prompt" in r.reason


def test_no_timestamps_skips_timing():
    yaw = [0, 0, 25, 30, 0, -25, -30, 0]
    assert run(["turn_left", "turn_right"], yaw).passed


# ---- pitch steps at extreme yaw (pose-estimate artifact)
def test_pitch_step_ignored_at_extreme_yaw():
    # a big right turn: the pose estimate also reports pitch +30 at yaw -84
    yaw = [0, 0, -30, -84, -84, -30, 0, 0]
    pitch = [-4, -4, -4, 31, 30, -2, -4, -4]
    r = run(["turn_right", "look_up"], yaw, pitch)
    assert not r.passed and r.reason == "step 2 (look_up) not completed"
    r = run(["look_up", "turn_right"], yaw, pitch)
    assert not r.passed and r.reason == "step 1 (look_up) not completed"
    # gate off -> the turn also counts as "look up" (the old behaviour)
    off = LivenessConfig(yaw_deg=20, pitch_deg=15, frontal_deg=12, frontal_frames=3,
                         min_motion=1.5, pitch_max_yaw_deg=None)
    assert evaluate_liveness(["look_up", "turn_right"], yaw, pitch, MOVING, None, off).passed


def test_pitch_step_counts_with_small_yaw():
    # a real look-up (Cody's video: yaw -1..-6 deg at pitch 33-44)
    yaw = [0, 0, -25, -5, -4, -2, 0]
    pitch = [-4, -4, -4, 33, 44, 10, -4]
    assert run(["turn_right", "look_up"], yaw, pitch).passed
    # just inside / outside the 25 deg gate
    assert run(["look_up", "turn_left"], [0, 24, 0, 30], [0, 20, 0, 0]).passed
    assert not run(["look_up", "turn_left"], [0, 26, 0, 30], [0, 20, 0, 0]).passed


# ---- three-step challenges with the default schedule (hold 1.5 s, 3 s per step, 300 ms)
CFG3 = LivenessConfig(yaw_deg=20, pitch_deg=15, frontal_deg=12, frontal_frames=3, min_motion=1.5,
                      hold_s=1.5, step_s=3.0, window_early_s=0.3, window_late_s=0.8)
# windows: step 1 [1.2, 5.3] s, step 2 [4.2, 8.3] s, step 3 [7.2, 11.3] s


def _trace3(moves, reaction_s=0.6, n=35, every_ms=300):
    """Frontal, then each move (step name) for 1.5 s starting reaction_s after its prompt."""
    yaw, pitch = [0.0] * n, [-4.0] * n
    for k, m in enumerate(moves):
        t0 = 1.5 + 3.0 * k + reaction_s
        for i in range(n):
            if t0 <= i * every_ms / 1000 < t0 + 1.5:
                if m == "turn_left":
                    yaw[i] = 35.0
                elif m == "turn_right":
                    yaw[i] = -35.0
                elif m == "look_up":
                    pitch[i] = 25.0
                elif m == "look_down":
                    pitch[i] = -25.0
    return yaw, pitch, [i * every_ms for i in range(n)]


def run3(steps, yaw, pitch, ts):
    return evaluate_liveness(steps, yaw, pitch, MOVING, ts, CFG3)


@pytest.mark.parametrize("steps", all_challenges(3))
def test_three_steps_pass_when_following_prompts(steps):
    assert run3(steps, *_trace3(steps)).passed


def test_three_steps_slow_reaction_still_passes():
    steps = ("turn_left", "look_down", "turn_right")
    assert run3(steps, *_trace3(steps, reaction_s=1.2)).passed


def test_three_steps_two_step_recording_fails():
    # a recording of only the first two moves cannot pass a 3-step challenge
    steps = ("turn_left", "turn_right", "look_up")
    r = run3(steps, *_trace3(steps[:2]))
    assert not r.passed and r.reason == "step 3 (look_up) not completed"


def test_three_steps_wrong_order():
    steps = ("turn_left", "turn_right", "look_up")
    r = run3(steps, *_trace3(("turn_left", "look_up", "turn_right")))
    assert not r.passed and r.reason == REASON_ORDER


def test_three_steps_moves_too_early_fail():
    # the right moves in the right order but all done in the first ~3 s (a replay started
    # early / not synced to the prompts): steps 2 and 3 land before their windows
    steps = ("turn_left", "turn_right", "look_up")
    n = 35
    yaw, pitch = [0.0] * n, [-4.0] * n
    yaw[5], yaw[6] = 35.0, 35.0      # 1.5-1.8 s
    yaw[8], yaw[9] = -35.0, -35.0    # 2.4-2.7 s
    pitch[11] = 25.0                 # 3.3 s
    r = run3(steps, yaw, pitch, [i * 300 for i in range(n)])
    assert not r.passed and r.reason == "step 2 (turn_right) not done while its prompt was shown"


def test_three_steps_third_step_window():
    # step 3 must land in [7.2, 11.3] s; at 6.9 s (in step 2's prompt) it is too early
    steps = ("turn_left", "turn_right", "look_up")
    n = 38
    ts = [i * 300 for i in range(n)]
    yaw = [0.0] * n
    pitch = [-4.0] * n
    for i in range(7, 10):
        yaw[i] = 35.0          # 2.1-2.7 s: step 1
    for i in range(16, 19):
        yaw[i] = -35.0         # 4.8-5.4 s: step 2
    early = list(pitch)
    early[23] = 25.0           # 6.9 s
    assert not run3(steps, yaw, early, ts).passed
    ok = list(pitch)
    ok[25] = 25.0              # 7.5 s
    assert run3(steps, yaw, ok, ts).passed
    late = list(pitch)
    late[37] = 25.0            # 11.1 s, inside the +0.8 s margin
    assert run3(steps, yaw, late, ts).passed
