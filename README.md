# FaceGuard

Face login with deepfake screening and a liveness challenge. A person claims an enrolled identity and follows random on-screen head movements in front of the webcam; the system signs them in only if every frame **matches** the enrolled identity, the face is judged **real**, and the head movements match the challenge (**live**).

| Component | Model |
|---|---|
| Face detection + alignment | SCRFD-10GF (InsightFace `buffalo_l`) |
| Verification | ArcFace ResNet50, 512-d embeddings, cosine similarity (InsightFace `buffalo_l`) |
| Liveness (head pose) | InsightFace `1k3d68` 3D landmarks → yaw/pitch per frame (InsightFace `buffalo_l`) |
| Fake detection | ViT-B/16 fine-tuned on DeepFakeFace from [`prithivMLmods/Deep-Fake-Detector-v2-Model`](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model) (see [Fine-tuned detector](#fine-tuned-detector); without it the app falls back to the base model) |
| Backend | FastAPI, SQLite |
| Frontend | React + TypeScript + Vite |

See [DESIGN.md](DESIGN.md) for the full design and API contract.

## Pipeline

```
image -> SCRFD detect (once) -> main face -> aligned 112x112 -> ArcFace -> cosine vs enrolled template
                                          -> margin crop 224x224 -> ViT -> P(fake)

REJECT_FAKE if P(fake) >= T_FAKE, else REJECT_MISMATCH if cosine < T_SIM, else ACCEPT  (NO_FACE if no usable face)
```

## Quick start (macOS, Apple Silicon)

Requires [uv](https://docs.astral.sh/uv/), Node 20+, and Xcode Command Line Tools (InsightFace compiles a Cython extension).

```bash
make setup            # uv sync (Python 3.11) + npm install
make data             # LFW (13,233 imgs) + DeepFakeFace sample (300 real / 300 fake)
make inference-test   # runs both models, prints a results table
make dev              # backend :8000 + frontend :5173
make seed             # (backend running) enroll 10 LFW celebrities
make test             # fast tests; `make test-models` runs real-model tests
make evaluate         # FAR/FRR/ROC on LFW pairs, detector metrics on the fake set
make attack-sim       # simulated L1 photo / L2 replay attacks against the login (writes report/attack_sim.*)
make attack-report    # summarise logged login attempts by attack label (writes report/attack_results.*)
```

The fine-tuned detector weights are not in git. Without them the app falls back to the base detector; run `make train-detector` (after `make data`) to build them, see [Fine-tuned detector](#fine-tuned-detector).

Open http://localhost:5173. Frontend without a backend: `cd frontend && npm run dev:mock`.
Backend without models (for UI work): `FACEGUARD_FAKE_PIPELINE=1 make backend`.

**Final presentation:** run `make demo` (starts everything without auto-reload, runs preflight, opens Chrome; `make demo-stop` to stop); the 9-minute run sheet is [report/final_demo_script.md](report/final_demo_script.md) and the slides are [report/slides/index.html](report/slides/index.html) (open in a browser, arrow keys, `F` fullscreen, `N` notes).

<!-- FINAL-DEMO -->

## Platform support

- **macOS, Apple Silicon** — primary platform. The full app (webcam login, enrollment, verification) was developed and tested here; the ViT detector runs on MPS, InsightFace on CPU via ONNX Runtime.
- **Linux x86_64 (CPU only)** — during final testing the backend ran on Linux: `uv sync --frozen` installed from the lock file unchanged, and `make test` (73 passed) and `make test-models` (8 passed, real models) both passed. Differences: there is no MPS, so the ViT runs on CPU and is slower; install `build-essential` (a C/C++ compiler for InsightFace's Cython extension) instead of Xcode Command Line Tools. The full webcam UI was not tested on Linux.

Thresholds are set in `backend/app/config.py` or with env vars `FACEGUARD_T_SIM`, `FACEGUARD_T_FAKE`; the detector with `FACEGUARD_DETECTOR`.

## Data

- **LFW** — Huang et al., 2007. Real celebrity faces for enrollment and verification. Downloaded from scikit-learn's figshare mirror, SHA-256 verified.
- **DeepFakeFace (DFF)** — Song et al., arXiv:2309.02218, 2023. [OpenRL/DeepFakeFace](https://huggingface.co/datasets/OpenRL/DeepFakeFace). 300 real (IMDB-WIKI) and 300 fake (100 SD inpainting, 100 InsightFace face swap, 100 SD v1.5 text-to-image), seed 1234. See `data/fakes/SOURCE.md` after download.

Milestone 1 used only public datasets. From Milestone 2, the two group members enrolled and tested with their own faces; their webcam images stay in `data/`, which is gitignored.

## Fine-tuned detector

The off-the-shelf detectors score near chance on DeepFakeFace (AUC 0.54 and 0.50), so the ViT is fine-tuned:

```bash
make train-detector   # download training pairs, crop faces, train 4 epochs, evaluate (~25 min)
```

- **Data:** 1,500 DeepFakeFace source photos, each giving a real image plus one fake (rotating inpainting / face swap / text-to-image). No source photo of the 600-image evaluation set is used (asserted in `scripts/download_train.py`). 90/10 train/validation split by source photo.
- **Inputs:** face crops from the app's own `FacePreprocessor`, so training sees exactly what inference sees.
- **Shortcut control:** DeepFakeFace's inpainting and face-swap fakes were stretched to 512×512, so their faces are 12–30% wider than in the source photo. Crop shape alone gives AUC 0.68. Training applies random aspect stretch, resolution loss and JPEG re-compression to **both** classes.
- **Recipe:** AdamW, lr 2e-5, batch 32, 4 epochs, cosine schedule, label smoothing 0.05; best epoch by validation AUC. Output in `data/models/detector-dff-ft-lowres/` (not in git).
- **Threshold:** the fine-tuned model still gives LFW's old, low-resolution news photos higher P(fake) than DeepFakeFace reals. `T_FAKE = 0.90` is calibrated on half of a 1,000-image LFW sample (split by person) to about 5% false positives, and checked on the other half.

| Held-out DeepFakeFace test (469 crops) | Base | Fine-tuned |
|---|---|---|
| ROC AUC | 0.548 | **0.950** |
| Fakes caught (at about 5% real false positives) | 8% | **52%** |
| LFW real photos flagged at the app threshold | — | 4.8% |

End to end through the live API (T_SIM 0.35, T_FAKE 0.90): genuine users 95% ACCEPT, impostors 100% rejected, and DeepFakeFace fakes 47% REJECT_FAKE, 35% REJECT_MISMATCH, 18% NO_FACE. All 40 seed enrollment photos are accepted (22 of 40 with the base detector).

**Limits:** results are in-domain (same generators as training). Choosing `FACEGUARD_T_FAKE=0.87` catches 63% of fakes at about 10% false positives on LFW. **Deepfakes of an enrolled person are the main weakness** (`make deepfake-attack`, [report/deepfake_attack.md](report/deepfake_attack.md)): InsightFace `inswapper_128` swaps of an enrolled author's face onto 50 other people's photos all matched him, and the detector caught only 7/50 (43 accepted at `/verify`). A face-swapped head-turn video run through the login decision was never flagged as fake (0/310 sequences), because the login scores only the 3 most frontal frames, where the swap is cleanest. Swaps of strangers (DeepFakeFace) were never accepted (0/100). **Face-swap detector (on by default):** a logistic-regression head on the fine-tuned ViT's features, trained on inswapper swaps of other people only ([report/swap_detector.md](report/swap_detector.md), `make train-swap-detector`, artifact in `data/models/swap-head/`, not in git). It cuts the image attack from 43/50 to 23/50 accepted and flags 160/270 face-swapped video logins (was 0), but genuine webcam logins score 0.83 to 0.89 against the 0.90 threshold, so real users can occasionally be rejected as fake. Turn it off with `FACEGUARD_SWAP_DETECTOR=0`.

## Face login and liveness (Milestone 2)

The **Log in** tab (the default view) runs a challenge-response login:

1. `POST /api/login/challenge` returns two random steps (configurable with `FACEGUARD_CHALLENGE_STEPS`; 3 steps give 24 orders instead of 10) from *turn left*, *turn right*, *look up*, *look down* (at least one left/right turn), a schedule (1.5 s looking straight, then 3 s per step) and a single-use challenge id that expires after 30 s.
2. The page shows the prompts over the live camera and captures a frame every 300 ms.
3. `POST /api/login` runs detection, ArcFace and head pose on every frame and the ViT on the 3 most frontal frames, then decides: `NO_FACE` → `REJECT_FAKE` (max P(fake) ≥ 0.90) → `REJECT_MISMATCH` (worst-frame cosine < 0.35) → `REJECT_LIVENESS` → `ACCEPT`.
4. On ACCEPT the server issues a session token (`GET /api/me`, `POST /api/logout`). Sessions and challenges live in memory.

**Liveness rules** (`backend/app/ml/liveness.py`): start facing the camera (|yaw| < 12°), then reach each step in order (yaw ±20°, pitch ±15°) while its prompt is on screen (−0.3 s / +0.8 s margin); *look up/down* only counts on a frame with |yaw| ≤ 25°, because at extreme head turns the pose estimate reports a false pitch that let a turn also pass "look up" ([report/liveness_hardening.md](report/liveness_hardening.md): replayed-video accepts 10.7% → 3.2%, no measured genuine cost); near-identical frames are rejected as a static photo. Head-pose signs were checked on 399 LFW faces (yaw tracks the nose offset, r = 0.88; a horizontal flip negates yaw, r = −0.998).

**Attack testing:** every login is logged to the `attempts` table with its scores and frames (`data/attempts/`, not in git). *Test mode* on the Log in page labels attempts (genuine, L1 photo, L2 replay) for `make attack-report`. `make attack-sim` replays LFW photos as static, hand-held and tilted photos (Level 1) and as head-turn recordings (Level 2). Results: `report/milestone2.pdf` (one page) and `report/milestone2_full.pdf` (full detail).

### Decision outcomes

The app returns five decisions; they map onto the assignment's three outcomes as follows.

| App decision | Assignment outcome | Meaning |
|---|---|---|
| `ACCEPT` | **Accept** | Matches the claimed identity, judged real, liveness challenge passed |
| `REJECT_MISMATCH` | **Reject (wrong person)** | Worst-frame cosine below `T_SIM` |
| `REJECT_FAKE` | **Reject (suspected fake or spoof)** | Max P(fake) over the 3 most frontal frames at or above `T_FAKE` |
| `REJECT_LIVENESS` | **Reject (suspected fake or spoof)** | Head movements did not follow the challenge, or the frames were static |
| `NO_FACE` | Input error — not a decision | No usable face found; the user retries |

<!-- FINAL-RESULTS -->

## Dependency notes

Problems hit while setting up, and their fixes:

1. **iCloud-synced Desktop breaks virtualenvs** — the project lives in `~/Developer`, not `~/Desktop`.
2. **InsightFace build** — `insightface==0.7.3` ships as an sdist and builds a Cython extension; needs Xcode CLT. Python 3.11 used for best arm64 wheel coverage of `onnxruntime`/`torch`.
3. **NumPy 2 incompatibility** — pinned `numpy<2.0` for InsightFace.
4. **Albumentations SSL warning at import** (uv's standalone Python lacks the system CA store) — set `NO_ALBUMENTATIONS_UPDATE=1` (done in code). Same root cause broke `urllib` downloads; fixed with a `certifi` SSL context.
5. **InsightFace model location** — `buffalo_l.zip` (282 MB) downloads on first use to `data/models/models/buffalo_l/` (it nests `models/` under `root=`). Hugging Face weights go to `~/.cache/huggingface` (~343 MB each).
6. **CoreML execution provider** is skipped for InsightFace (forced CPU) for stability; ViT runs on MPS.
7. **transformers 5.x** works with the v4-style `AutoImageProcessor` / `AutoModelForImageClassification` API unchanged.
8. **scikit-image FutureWarning** from `face_align` (`SimilarityTransform.estimate` deprecated) — harmless.
9. **Detector label order differs between models** (`Realism/Deepfake` vs `Real/Fake`) — P(fake) index is found from `model.config.id2label`, never hard-coded.
10. **Face selection bug** — raw SCRFD boxes for faces cut off at the image edge extend past it and beat the centred subject on LFW crops. Fixed by ranking faces by image-clipped area weighted toward the centre.

## Labor division

Split 50/50; modality and model choices and end-to-end testing were joint.

| Member | Responsibilities |
|---|---|
| Cody Kandarian | Verification (ArcFace) integration; face detection, alignment and main-face selection; FastAPI backend and SQLite storage; environment and dependency fixes; LFW data, seed enrollment and verification evaluation; GitHub repository |
| Raleigh Tognela | Deepfake detector selection and integration; DeepFakeFace data, detector fine-tuning and threshold calibration; detection evaluation; React web interface; inference-test screenshots and report |

## AI tool usage

We used Claude (Anthropic), model Claude Opus 5.5, as a coding and writing assistant throughout the project: scaffolding, ML and backend code, the React UI, tests, evaluation and attack scripts, detector fine-tuning, and drafting the reports and this README; in the final week a Claude Code session coordinated several agents on separate branches for hardening, the deepfake attack evaluation, slides and the demo kit. Both members reviewed the AI-generated code and can explain every part of it. We validated it with the pytest suites (73 fast tests and 8 real-model tests), the real-model inference tests (`report/inference_test.txt`, `report/inference_test_ft.txt`), the LFW verification evaluation (`report/eval_summary.md`), the detector's held-out evaluation, the simulated attacks (`report/attack_sim.md`) and real webcam login tests. Every reported number comes from a script or test in this repository that can be re-run. The dated log of what was generated and how it was checked is in [report/ai_usage_log.md](report/ai_usage_log.md).

## Acknowledgments

External code, models, datasets and tools used in FaceGuard:

- **InsightFace `buffalo_l`** ([deepinsight/insightface](https://github.com/deepinsight/insightface)) — SCRFD-10GF face detector, ArcFace ResNet50 recognition model (`w600k_r50`, trained on WebFace600K), and `1k3d68` 3D landmark model used for head pose. Model weights are for non-commercial research use under InsightFace's license.
- **[prithivMLmods/Deep-Fake-Detector-v2-Model](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model)** — ViT-B/16 deepfake classifier (fine-tune of [`google/vit-base-patch16-224-in21k`](https://huggingface.co/google/vit-base-patch16-224-in21k)), Apache-2.0; the starting point for our fine-tuned detector.
- **[dima806/deepfake_vs_real_image_detection](https://huggingface.co/dima806/deepfake_vs_real_image_detection)** — ViT deepfake classifier evaluated as a baseline (`report/eval_summary.md`) and kept as the configured fallback; Apache-2.0.
- **Labeled Faces in the Wild (LFW)** — enrollment, verification evaluation and threshold calibration; downloaded via scikit-learn's mirror.
- **[DeepFakeFace](https://huggingface.co/datasets/OpenRL/DeepFakeFace) (OpenRL)** — real (IMDB-WIKI) and generated (Stable Diffusion inpainting, InsightFace face swap, Stable Diffusion v1.5 text-to-image) faces for detector fine-tuning and evaluation.
- **Libraries:** [Hugging Face transformers](https://github.com/huggingface/transformers), [PyTorch](https://pytorch.org/), [ONNX Runtime](https://onnxruntime.ai/), [FastAPI](https://fastapi.tiangolo.com/), [React](https://react.dev/) and [Vite](https://vite.dev/), plus OpenCV, NumPy, scikit-learn and the other dependencies pinned in `backend/uv.lock` and `frontend/package-lock.json`.
- **AI tools:** Claude Opus 5.5 (Anthropic), see [AI tool usage](#ai-tool-usage).

## Citations

- Deng, Guo, Xue, Zafeiriou. ArcFace: Additive Angular Margin Loss for Deep Face Recognition. CVPR 2019.
- Guo, Deng, Lattas, Zafeiriou. Sample and Computation Redistribution for Efficient Face Detection (SCRFD). ICLR 2022.
- InsightFace: 2D and 3D Face Analysis Project (`buffalo_l` model pack incl. `1k3d68`). https://github.com/deepinsight/insightface, accessed 2026-11-21.
- Zhu et al. WebFace260M: A Benchmark Unveiling the Power of Million-Scale Deep Face Recognition. CVPR 2021 (training data of `w600k_r50`).
- Dosovitskiy et al. An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR 2021.
- prithivMLmods. Deep-Fake-Detector-v2-Model. Hugging Face model card, accessed 2026-11-21.
- dima806. deepfake_vs_real_image_detection. Hugging Face model card, accessed 2026-11-21.
- Huang, Ramesh, Berg, Learned-Miller. Labeled Faces in the Wild. UMass Amherst TR 07-49, 2007.
- Song, Huang, Dong, Tu. Robustness and Generalizability of Deepfake Detection: A Study with Diffusion Models. arXiv:2309.02218, 2023.
- Rothe, Timofte, Van Gool. Deep Expectation of Real and Apparent Age from a Single Image Without Facial Landmarks (IMDB-WIKI). IJCV 2018.
- Rombach, Blattmann, Lorenz, Esser, Ommer. High-Resolution Image Synthesis with Latent Diffusion Models (Stable Diffusion). CVPR 2022.
