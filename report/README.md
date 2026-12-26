# Reports and results

Every number here was produced by a script in `scripts/` (the generating command is noted at the top of each file).

## Write-ups

| File | What it is |
|---|---|
| [slides/index.html](slides/index.html) | Final presentation (open in a browser; arrow keys, `F` fullscreen, `N` notes) |

## Evaluation results

| File | Command | What it measures |
|---|---|---|
| [eval_summary.md](eval_summary.md) | `make evaluate` | Verification ROC/FAR/FRR on 6,000 LFW pairs; base detector metrics |
| [detector_ft.json](detector_ft.json) | `make train-detector` | Fine-tuned ViT: held-out AUC, threshold calibration |
| [inference_test.txt](inference_test.txt), [inference_test_ft.txt](inference_test_ft.txt) | `make inference-test` | Real-model smoke test (base and fine-tuned detector) |
| [attack_sim.md](attack_sim.md) | `make attack-sim` | Simulated photo (L1) and video-replay (L2) attacks against the login |
| [liveness_hardening.md](liveness_hardening.md), [attack_sim_hardened.md](attack_sim_hardened.md) | `attack_sim.py --compare-only` | Challenge designs compared: 2 vs 3 steps, pitch-step yaw gate |
| [deepfake_attack.md](deepfake_attack.md) | `make deepfake-attack` | Face-swap deepfakes of an enrolled (consenting) author |
| [swap_detector.md](swap_detector.md) | `make train-swap-detector` | Face-swap head: before/after attacks, genuine false rejects |
| [attack_results.md](attack_results.md) | `make attack-report` | Summary of logged webcam login attempts |

`figures/` and `screenshots/` hold the images used in the reports. The `.json` files are the raw outputs behind the `.md` tables.

## Demo materials

