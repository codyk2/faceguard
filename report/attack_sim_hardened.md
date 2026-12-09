# Liveness hardening: challenge design comparison

Generated 2026-12-09T18:08:42+00:00 by `cd backend && uv run python ../scripts/attack_sim.py --compare-only --out attack_sim_hardened` (seed 1234). LFW replay recordings: poses from report/attack_sim.json.

## Liveness design comparison

Same attacks and simulated users under each challenge design (evaluate_login with the settings overridden). Cody's video: 53 frames every 300 ms. Pose-level rows: 2000 trials each. `live` = liveness passed; `accept` = full decision ACCEPT.

| | main: 2 steps | 2 steps + pitch gate | 3 steps | 3 steps + pitch gate | 3 steps + gate + late 0.5 s |
|---|---|---|---|---|---|
| possible orderings | 10 | 10 | 24 | 24 | 24 |
| capture (s) / frames | 7.5 / 26 | 7.5 / 26 | 10.5 / 36 | 10.5 / 36 | 10.5 / 36 |
| **L2-video** live (all offsets x challenges) | 37/280 (13.2%) | 14/280 (5.0%) | 20/432 (4.6%) | 0/432 (0.0%) | 0/432 (0.0%) |
| **L2-video** ACCEPT | 30/280 (10.7%) | 9/280 (3.2%) | 20/432 (4.6%) | 0/432 (0.0%) | 0/432 (0.0%) |
| L2-sweep (4-move recording) live | 12.7% | 9.3% | 6.3% | 4.1% | 4.0% |
| L2 LFW recordings vs every challenge, live | 0/40 | 0/40 | 0/96 | 0/96 | 0/96 |
| L2 LFW recordings vs matching challenges, 1200 ms late, live | 4/4 | 4/4 | 0/8 | 0/8 | 0/8 |
| **genuine** (react 0.3-0.8 s) live | 99.6% | 99.6% | 99.3% | 99.3% | 99.3% |
| genuine, slow (react 0.8-1.5 s) live | 99.8% | 99.7% | 99.2% | 99.2% | 99.2% |
| genuine-video ACCEPT, full +-80 deg turns (real frames, no look_down) | 34.0% (68/200) | 34.0% (68/200) | 0.0% (0/200) | 0.0% (0/200) | 0.0% (0/200) |
| genuine-video ACCEPT, 30-55 deg turns | 97.0% (194/200) | 97.0% (194/200) | 93.0% (186/200) | 93.0% (186/200) | 93.0% (186/200) |

Genuine liveness pass rate by fixed reaction delay (s):

| design | 0.2 | 0.5 | 0.8 | 1.1 | 1.4 | 1.7 | 2.0 | 2.5 | 3.0 | 3.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| main: 2 steps | 99.8% | 99.8% | 99.8% | 99.8% | 99.8% | 100.0% | 99.8% | 91.0% | 6.5% | 0.8% |
| 2 steps + pitch gate | 99.8% | 99.8% | 99.8% | 99.8% | 99.8% | 100.0% | 99.8% | 90.2% | 0.0% | 0.0% |
| 3 steps | 99.5% | 99.2% | 99.0% | 99.2% | 100.0% | 99.2% | 99.0% | 90.2% | 5.2% | 0.0% |
| 3 steps + pitch gate | 99.5% | 99.2% | 99.0% | 99.2% | 100.0% | 99.2% | 98.8% | 88.8% | 0.0% | 0.0% |
| 3 steps + gate + late 0.5 s | 99.5% | 99.2% | 99.0% | 99.2% | 100.0% | 99.2% | 98.2% | 86.5% | 0.0% | 0.0% |

L2 LFW recordings, matching challenges (starting left->right), pass by start delay (ms):

| design | 0 | 300 | 600 | 900 | 1200 | 1500 | 1800 | 2100 | 2400 |
|---|---|---|---|---|---|---|---|---|---|
| main: 2 steps | 0/4 | 0/4 | 0/4 | 0/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| 2 steps + pitch gate | 0/4 | 0/4 | 0/4 | 0/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| 3 steps | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| 3 steps + pitch gate | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| 3 steps + gate + late 0.5 s | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |

L2-video decisions and the challenges it passed:

- **main: 2 steps** (28 offsets x 10 challenges, 26 frames): {'REJECT_LIVENESS': 170, 'ACCEPT': 30, 'REJECT_MISMATCH': 80}; live by challenge: {'look_up->turn_left': 11, 'turn_right->turn_left': 7, 'turn_left->look_up': 7, 'turn_right->look_up': 6, 'look_up->turn_right': 6}
- **2 steps + pitch gate** (28 offsets x 10 challenges, 26 frames): {'REJECT_LIVENESS': 191, 'ACCEPT': 9, 'REJECT_MISMATCH': 80}; live by challenge: {'turn_right->turn_left': 7, 'turn_left->look_up': 7}
- **3 steps** (18 offsets x 24 challenges, 36 frames): {'REJECT_LIVENESS': 220, 'ACCEPT': 20, 'REJECT_MISMATCH': 192}; live by challenge: {'turn_right->turn_left->look_up': 7, 'turn_right->look_up->turn_left': 7, 'look_up->turn_right->turn_left': 6}
- **3 steps + pitch gate** (18 offsets x 24 challenges, 36 frames): {'REJECT_LIVENESS': 240, 'REJECT_MISMATCH': 192}; live by challenge: none
- **3 steps + gate + late 0.5 s** (18 offsets x 24 challenges, 36 frames): {'REJECT_LIVENESS': 240, 'REJECT_MISMATCH': 192}; live by challenge: none

Genuine failure reasons (react 0.3-0.8 s):

- **main: 2 steps**: {'step 1 (look_up) not completed': 3, 'step 2 (turn_left) not completed': 2, 'step 1 (turn_left) not completed': 2, 'step 2 (look_up) not done while its prompt was shown': 1}; genuine-video decisions: full turns {'ACCEPT': 68, 'REJECT_MISMATCH': 132}, 30-55 deg {'ACCEPT': 194, 'REJECT_MISMATCH': 6}
- **2 steps + pitch gate**: {'step 1 (look_up) not completed': 3, 'step 2 (turn_left) not completed': 2, 'step 1 (turn_left) not completed': 2, 'step 2 (look_up) not completed': 2}; genuine-video decisions: full turns {'ACCEPT': 68, 'REJECT_MISMATCH': 132}, 30-55 deg {'ACCEPT': 194, 'REJECT_MISMATCH': 6}
- **3 steps**: {'step 1 (turn_left) not completed': 4, 'step 3 (look_up) not completed': 3, 'step 2 (look_up) not done while its prompt was shown': 2, 'step 3 (look_up) not done while its prompt was shown': 2}; genuine-video decisions: full turns {'REJECT_MISMATCH': 200}, 30-55 deg {'ACCEPT': 186, 'REJECT_MISMATCH': 14}
- **3 steps + pitch gate**: {'step 3 (look_up) not completed': 5, 'step 1 (turn_left) not completed': 4, 'step 2 (look_up) not completed': 3, 'step 1 (look_up) not completed': 1}; genuine-video decisions: full turns {'REJECT_MISMATCH': 200}, 30-55 deg {'ACCEPT': 186, 'REJECT_MISMATCH': 14}
- **3 steps + gate + late 0.5 s**: {'step 3 (look_up) not completed': 5, 'step 1 (turn_left) not completed': 4, 'step 2 (look_up) not completed': 3, 'step 1 (look_up) not completed': 1}; genuine-video decisions: full turns {'REJECT_MISMATCH': 200}, 30-55 deg {'ACCEPT': 186, 'REJECT_MISMATCH': 14}
