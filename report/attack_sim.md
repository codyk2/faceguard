# Attack simulation: login liveness challenge

Generated 2026-12-06T19:09:54+00:00 by `make attack-sim` (scripts/attack_sim.py). People: George_W_Bush, Colin_Powell, Tony_Blair, Donald_Rumsfeld. 20 trials per scenario, seed 1234.
Thresholds: t_sim 0.35, t_fake 0.9, yaw 20.0 deg, pitch 15.0 deg, frontal 12.0 deg, min motion 1.5.
Same decision function as POST /api/login (app.ml.login.evaluate_login); decision order NO_FACE > REJECT_FAKE > REJECT_MISMATCH > REJECT_LIVENESS > ACCEPT, so a liveness failure is only visible as the decision when the face and fake checks pass. `live` = liveness passed regardless of the other checks.

| scenario | trials | ACCEPT | REJECT_LIVENESS | REJECT_FAKE | REJECT_MISMATCH | NO_FACE | live | mean sim | mean P(fake) | mean motion |
|---|---|---|---|---|---|---|---|---|---|---|
| L1-static | 20 | 0 | 19 | 1 | 0 | 0 | 0/20 | 0.804 | 0.35 | 0.0 |
| L1-handheld | 20 | 0 | 17 | 3 | 0 | 0 | 0/20 | 0.779 | 0.595 | 8.769 |
| L1-tilt | 20 | 0 | 17 | 3 | 0 | 0 | 0/20 | 0.765 | 0.619 | 11.449 |
| L2-replay | 20 | 0 | 15 | 5 | 0 | 0 | 0/20 | 0.79 | 0.666 | 48.695 |
| L2-replay-unsynced | 20 | 0 | 15 | 5 | 0 | 0 | 0/20 | 0.798 | 0.666 | 48.695 |

Liveness failure reasons:

- **L1-static**: frames are static (photo?) x20
- **L1-handheld**: step 1 (turn_left) not completed x9, step 1 (turn_right) not completed x5, step 1 (look_up) not completed x5, step 1 (look_down) not completed x1
- **L1-tilt**: step 1 (turn_left) not completed x7, step 1 (look_up) not completed x6, step 1 (turn_right) not completed x4, step 1 (look_down) not completed x3
- **L2-replay**: step 2 (look_up) not completed x6, steps completed out of order x5, step 1 (look_up) not completed x4, step 1 (look_down) not completed x3, step 2 (look_down) not completed x2
- **L2-replay-unsynced**: step 2 (look_down) not completed x8, step 2 (look_up) not completed x4, step 1 (look_down) not completed x3, step 1 (look_up) not completed x2, step 2 (turn_right) not done while its prompt was shown x2, steps completed out of order x1

## Tilting a printed photo (calibration, mean over the frontal photos)

| tilt (deg) | -45 | -30 | -20 | -10 | 0 | 10 | 20 | 30 | 45 |
|---|---|---|---|---|---|---|---|---|---|
| est. yaw, vertical-axis tilt | -7.2 | -4.7 | -3.1 | -1.4 | 0.1 | 1.5 | 3.1 | 4.7 | 8.3 |
| est. pitch, vertical-axis tilt | -4.7 | -3.8 | -3.9 | -3.8 | -3.9 | -4.0 | -3.9 | -4.2 | -4.5 |
| est. pitch, horizontal-axis tilt | -7.7 | -5.5 | -4.9 | -4.3 | -3.9 | -3.2 | -2.4 | -1.5 | 0.1 |
| est. yaw, horizontal-axis tilt | 0.1 | -0.2 | -0.0 | 0.1 | 0.1 | 0.2 | -0.0 | 0.1 | 0.1 |

Hand-held wobble (+-3 deg in-plane, +-3% scale): estimated yaw range within a sequence mean 0.47 / max 0.72 deg, pitch range mean 0.53 / max 0.94 deg.

## L2 replay: start delay vs the matching challenge (turn_left -> turn_right)

Liveness passes / recordings when playback starts this late relative to the prompts:

| delay (ms) | 0 | 300 | 600 | 900 | 1200 | 1500 | 1800 | 2100 | 2400 |
|---|---|---|---|---|---|---|---|---|---|
| live | 0/4 | 0/4 | 0/4 | 0/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |

## L2 replay: every challenge against every recording (playback synced to the prompts)

Exhaustive liveness pass rate: 0.0 (1 of the 10 possible challenges = 0.1 is the design expectation for a recording with one left->right turn).

| challenge | George_W_Bush | Colin_Powell | Tony_Blair | Donald_Rumsfeld |
|---|---|---|---|---|
| turn_left->turn_right | - / REJECT_LIVENESS | - / REJECT_FAKE | - / REJECT_LIVENESS | - / REJECT_LIVENESS |
| turn_left->look_up | - / REJECT_LIVENESS | - / REJECT_FAKE | - / REJECT_LIVENESS | - / REJECT_LIVENESS |
| turn_left->look_down | - / REJECT_LIVENESS | - / REJECT_FAKE | - / REJECT_LIVENESS | - / REJECT_LIVENESS |
| turn_right->turn_left | - / REJECT_LIVENESS | - / REJECT_FAKE | - / REJECT_LIVENESS | - / REJECT_LIVENESS |
| turn_right->look_up | - / REJECT_LIVENESS | - / REJECT_FAKE | - / REJECT_LIVENESS | - / REJECT_LIVENESS |
| turn_right->look_down | - / REJECT_LIVENESS | - / REJECT_FAKE | - / REJECT_LIVENESS | - / REJECT_LIVENESS |
| look_up->turn_left | - / REJECT_LIVENESS | - / REJECT_FAKE | - / REJECT_LIVENESS | - / REJECT_LIVENESS |
| look_up->turn_right | - / REJECT_LIVENESS | - / REJECT_FAKE | - / REJECT_LIVENESS | - / REJECT_LIVENESS |
| look_down->turn_left | - / REJECT_LIVENESS | - / REJECT_FAKE | - / REJECT_LIVENESS | - / REJECT_LIVENESS |
| look_down->turn_right | - / REJECT_LIVENESS | - / REJECT_FAKE | - / REJECT_LIVENESS | - / REJECT_LIVENESS |

Multi-frame analysis latency (12 frames, 640x480): mean 1.973 s, max 2.518 s.
