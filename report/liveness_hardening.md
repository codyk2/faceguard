# Liveness hardening against video replay (branch agent/a4-liveness)

Full numbers: `report/attack_sim_hardened.md` / `.json`, from
`cd backend && uv run python ../scripts/attack_sim.py --compare-only --out attack_sim_hardened`
(seed 1234, 2000 pose-level trials per design, real models on CPU).

## What changed

1. **Three-step challenges** (`FACEGUARD_CHALLENGE_STEPS`, default 3): distinct steps, at least
   one yaw turn, random order. Possible orderings: 2 steps = 10, 3 steps = 24 (4 steps would also
   be 24). `random_steps()` / `all_challenges(n)` in `backend/app/ml/liveness.py`.
2. **Pitch-step yaw gate** (`FACEGUARD_LIVENESS_PITCH_MAX_YAW_DEG`, default 25, negative = off):
   look_up / look_down only counts on a frame with |yaw| <= 25 deg. Why: in Cody's head-turn video,
   at |yaw| > 75 deg the pose estimate also reports pitch +17 to +31 deg, so a head **turn** also
   passed "look up". Every replay pass of that video under 3 steps used this artifact.
3. Capture: 1.5 s + 3 x 3 s = 10.5 s, 35 frames at 300 ms. `challenge_max_frames` 28 -> 36. TTL
   stays 30 s. The login page already follows the server's schedule (steps, step_seconds,
   max_frames), so the frontend did not need changes.
4. **Not changed:** the late window stays at 0.8 s. Setting it to 0.5 s blocked no extra attack
   in any test and only lowered the pass rate for very slow users (2.5 s reaction: 88.8% -> 86.5%).
   Random per-step durations would need a schema change (`step_seconds` is one number), so they
   are not done.

## Before / after

| | main (2 steps) | **branch (3 steps + gate)** | 2 steps + gate only |
|---|---|---|---|
| orderings | 10 | **24** | 10 |
| L2-video: Cody's real video, every offset x challenge, liveness passed | 37/280 (13.2%) | **0/432 (0.0%)** | 14/280 (5.0%) |
| L2-video ACCEPT | 30/280 (10.7%) | **0/432 (0.0%)** | 9/280 (3.2%) |
| L2-sweep: recording of all 4 moves in random order, random start time (pose level) | 12.7% | **4.1%** | 9.3% |
| LFW left->right recordings, matching challenges, started >= 1.2 s late | 4/4 | **0/8** | 4/4 |
| Genuine, 0.3-0.8 s reaction (pose level, all challenges) | 99.6% | **99.3%** | 99.6% |
| Genuine, 0.8-1.5 s reaction | 99.8% | **99.2%** | 99.7% |
| Genuine on real video frames, 30-55 deg turns, full decision | 97.0% | **93.0%** | 97.0% |
| Capture / frames / analysis on 2-core CPU | 7.5 s / 26 / 9.0 s | 10.5 s / 36 / 11.3 s | 7.5 s / 26 / 9.0 s |

The main-branch numbers match the published ones (37/280 live, 30 ACCEPT; the LFW delay table
0/4 below 1.2 s and 4/4 from 1.2 s on).

## Genuine impact

- Following the prompts (pose level): 99.6% -> 99.3%. Pass rate stays >= 98.8% up to a 2 s reaction.
- **Real risk: steep look-ups.** Similarity to Cody's template on the video frames stays 0.55-0.81
  on every turned frame (|yaw| > 20, up to 84 deg) but drops to **0.30-0.34** at pitch 43-45 deg
  (frames 45-47), below T_SIM 0.35, so a steep look-up
  gives REJECT_MISMATCH under **either** design. Every 3-step challenge has at least one pitch step
  (75% include look_up, vs 40% for 2 steps), so it happens more often: real-frame genuine accepts
  97% -> 93%. With the full 45 deg look-up from the video, the real-frame test accepts 34% (main)
  vs 0% (branch). This is a matching limit, not a liveness one.
- The capture takes 3 s longer and the analysis 2.3 s longer on this CPU (faster on the Mac).

## Recommendation

**Merge, if Cody rehearses with it.** The gate cuts the replay ACCEPT rate on the real video from
10.7% to 3.2% at no measured cost to genuine users. Three steps take it to 0% and cut the
4-move recording from 12.7% to 4.1%. The cost is about 4 points on the real-frame genuine test,
caused by steep look-ups. For the demo, tilt the head up or down only about 20-30 deg. If rehearsal
still shows rejections, `FACEGUARD_CHALLENGE_STEPS=2 FACEGUARD_CHALLENGE_MAX_FRAMES=28` brings back
the 2-step schedule without a code change and keeps the gate. Limits: pose-level users are
simulated from one person's head-turn profiles; look_down is a mirrored look_up (it is not in the
video); feeding the frames in directly is a stronger replay than a phone held up to the camera.
