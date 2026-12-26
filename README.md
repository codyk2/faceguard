# FaceGuard

[![tests](https://github.com/codyk2/faceguard/actions/workflows/tests.yml/badge.svg)](https://github.com/codyk2/faceguard/actions/workflows/tests.yml)

**Face login that checks three things before letting you in: it's you, the image is real, and you're live.**

A user claims an enrolled identity and follows random on-screen head movements in front of the webcam. FaceGuard signs them in only if every frame **matches** the enrolled face (ArcFace), the face is judged **real** rather than a deepfake (a fine-tuned ViT), and the head movements follow the random challenge (**liveness** from 3D head pose).

Built by [Cody Kandarian](https://github.com/codyk2) and Raleigh Tognela ([who did what](#team)).

<p align="center">
  <img src="report/screenshots/card_accept.png" width="48%" alt="Verification result card: accepted, with similarity and fake-probability bars">
  <img src="report/figures/heat_swap.png" width="48%" alt="ViT attention heatmap on a face-swap image flagged as fake">
</p>

## Highlights

| | Result |
|---|---|
| Face verification (LFW, 6,000 pairs) | ROC AUC **0.996**; at the chosen threshold, **0% false accepts**, 1.1% false rejects |
| Deepfake detector (held-out DeepFakeFace) | ROC AUC **0.55 → 0.95** after fine-tuning the ViT; off-the-shelf detectors scored at chance |
| Photo attacks (Level 1) | **0 / 60** simulated photo attacks passed liveness |
| Replayed-video attacks (Level 2) | Real head-turn video replayed against every challenge: **10.7% → 3.2%** accepted after hardening |
| Tests | 162 fast tests + 8 real-model tests (`make test`, `make test-models`) |

The weak spot is documented as well: face-swap deepfakes of an enrolled person (see [Limitations](#limitations)).

## How it works

```
webcam frames (every 300 ms, while random prompts like "turn left" → "look up" are shown)
   │
   ├─ SCRFD face detection ─► aligned 112×112 ─► ArcFace 512-d embedding ─► cosine vs enrolled template
   ├─ 224×224 face crop (3 most frontal frames) ─► ViT-B/16 + face-swap head ─► P(fake)
   └─ 1k3d68 3D landmarks ─► yaw / pitch per frame ─► did each move happen, in order, on time?

NO_FACE → REJECT_FAKE (P(fake) ≥ 0.90) → REJECT_MISMATCH (worst frame < 0.35) → REJECT_LIVENESS → ACCEPT
```

| Component | Model / tool |
|---|---|
| Face detection and alignment | SCRFD-10GF (InsightFace `buffalo_l`) |
| Verification | ArcFace ResNet-50, 512-d embeddings, cosine similarity |
| Liveness | InsightFace `1k3d68` 3D landmarks → head yaw and pitch |
| Fake detection | ViT-B/16 ([Deep-Fake-Detector-v2](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model)) fine-tuned on DeepFakeFace, plus a logistic-regression face-swap head |
| Backend | FastAPI, SQLite |
| Frontend | React, TypeScript, Vite |

**Login flow.** `POST /api/login/challenge` returns two random steps (at least one left/right turn; 10 possible orders) and a single-use challenge that expires after 30 s. The page shows the prompts over the live camera, and sends each frame to `POST /api/login/frame` as it is captured. `POST /api/login` then scores them. The server times each frame by when it arrives and ignores any time the client claims. Liveness requires starting face-on (|yaw| < 12°), then reaching each step in order (yaw ±20°, pitch ±15°) while its prompt is shown. Near-identical frames are rejected as a static photo. On ACCEPT the server issues a session token (`GET /api/me`, `POST /api/logout`).

**Fine-tuned detector.** The training set is 1,500 DeepFakeFace source photos, each giving a real image and one fake. No evaluation photo is used for training, and the split is by source photo. DeepFakeFace's fakes are stretched to 512×512, so crop shape alone gives AUC 0.68. To stop the model learning that shortcut, training applies random stretch, downscaling and JPEG re-compression to **both** classes. `T_FAKE = 0.90` is calibrated on LFW to about 5% false positives on real photos.

The full design and API contract are in [DESIGN.md](DESIGN.md).

## Quick start

Requires macOS on Apple Silicon (primary) or Linux x86_64 (CPU only), plus [uv](https://docs.astral.sh/uv/), Node 20+, and a C/C++ compiler (Xcode Command Line Tools or `build-essential`) for InsightFace.

```bash
make setup            # uv sync (Python 3.11) + npm install
make data             # LFW + a DeepFakeFace sample (300 real / 300 fake)
make dev              # backend on :8000, frontend on http://localhost:5173
make admin-token      # needed in the UI to enroll, delete and read the attempt log
make seed             # (with the backend running) enroll 10 LFW celebrities
```

Optional:

```bash
make train-detector   # build the fine-tuned ViT (~25 min); without it the app uses the base model
make test             # fast tests; `make test-models` runs the real models
make evaluate         # FAR/FRR/ROC on LFW pairs and detector metrics
make attack-sim       # simulated photo and video-replay attacks against the login
```

To work on the UI without the backend, run `cd frontend && npm run dev:mock`. To run the backend without models, use `FACEGUARD_FAKE_PIPELINE=1 make backend`. Thresholds live in `backend/app/config.py`, and you can override them with `FACEGUARD_T_SIM`, `FACEGUARD_T_FAKE`, `FACEGUARD_CHALLENGE_STEPS` and `FACEGUARD_SWAP_DETECTOR`.

Model weights and data are downloaded on first use and are not in git. InsightFace weights are for non-commercial research use.

## Access control

Enrolling, deleting a person and reading the attempt log need an admin token, sent as `X-Admin-Token`. Set `FACEGUARD_ADMIN_TOKEN`, or let the backend generate one in `data/admin_token` on first start. Deleting a person also deletes the images saved from their login attempts and ends their sessions; the log rows stay.

## Limitations

- **A scripted client can still send its own frames.** Server timing means the movements must arrive while each prompt is shown, but nothing proves the frames came from a real camera. Someone with footage of an enrolled person doing each movement could send the right clip at the right moment.
- **This is a prototype, not a deployable login service.** The list of enrolled names and the verify and detect endpoints are open, there is no rate limiting, and images from login attempts are kept until the person is deleted.
- **Deepfakes of an enrolled person are the main weakness** ([report/deepfake_attack.md](report/deepfake_attack.md)). An enrolled user's face (with consent) was swapped onto 50 other people's photos using `inswapper_128`, and every swap still matched them. The base detector caught only 7 of 50. The face-swap head cuts accepted swaps from 43/50 to 23/50, but genuine webcam logins score 0.83–0.89 against its 0.90 threshold, so real users are occasionally rejected.
- **Video replay** still passes about 3% of challenges. Three-step challenges reduce this to 0% in simulation, at the cost of a longer login ([report/liveness_hardening.md](report/liveness_hardening.md)).
- The detector results are in-domain, meaning the same generators were used for training and evaluation. The full webcam UI was tested only on macOS.

## Repository layout

```
backend/app/        FastAPI app: api/ (routes), ml/ (pipeline, liveness, detectors), store.py (SQLite)
backend/tests/      pytest suites (fast + real-model)
frontend/src/       React UI: pages/ (Log in, Enroll, Verify, Identities), components/, lib/
scripts/            data download, training, evaluation and attack simulations
report/             evaluation results and figures (see report/README.md)
```

## Write-ups

- [Results index](report/README.md): every evaluation and attack result, with the command that produced it
- [DESIGN.md](DESIGN.md): design and API contract

## Team

Work was split 50/50, and the model choices and end-to-end testing were joint.

| Member | Focus |
|---|---|
| Cody Kandarian | ArcFace verification, face detection and alignment, FastAPI backend and storage, environment, LFW evaluation |
| Raleigh Tognela | Deepfake detector selection, fine-tuning and calibration, detection evaluation, React interface |

## Notes

**Data and privacy.** Verification and detector evaluation use only public datasets (LFW and DeepFakeFace). Webcam login testing used consenting people's faces. Those images, the attempt logs and the database stay in `data/`, which is gitignored. No personal biometric data is in this repository.

**AI assistance.** Built with Claude (Anthropic) as a coding assistant. Every reported number comes from a script or test in this repository that can be re-run.

<details>
<summary><b>Setup notes</b> (problems hit and how they were fixed)</summary>

1. **iCloud-synced Desktop breaks virtualenvs.** Keep the project outside `~/Desktop`.
2. **InsightFace build.** `insightface==0.7.3` is an sdist with a Cython extension and needs a compiler. Python 3.11 is used for arm64 wheel coverage of `onnxruntime` and `torch`.
3. **NumPy 2.** InsightFace is incompatible with it, so `numpy<2.0` is pinned.
4. **SSL errors with uv's standalone Python.** Set `NO_ALBUMENTATIONS_UPDATE=1` and use a `certifi` SSL context for downloads.
5. **InsightFace model location.** `buffalo_l` (282 MB) unpacks to `data/models/models/buffalo_l/`.
6. **CoreML provider.** Skipped for InsightFace (CPU) for stability. The ViT runs on MPS.
7. **Label order differs between detectors** (`Realism/Deepfake` vs `Real/Fake`). The P(fake) index is read from `model.config.id2label`.
8. **Face selection.** Raw SCRFD boxes for faces cut off at the image edge extend past it and beat the centred subject on LFW crops. Faces are now ranked by image-clipped area, weighted toward the centre.

</details>

## Acknowledgments and citations

- **InsightFace `buffalo_l`** ([deepinsight/insightface](https://github.com/deepinsight/insightface)): SCRFD, ArcFace `w600k_r50` and `1k3d68`. Non-commercial research license.
- **[prithivMLmods/Deep-Fake-Detector-v2-Model](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model)** (Apache-2.0): the starting point for the fine-tuned detector. **[dima806/deepfake_vs_real_image_detection](https://huggingface.co/dima806/deepfake_vs_real_image_detection)** (Apache-2.0): a baseline.
- **Datasets:** Labeled Faces in the Wild and [DeepFakeFace](https://huggingface.co/datasets/OpenRL/DeepFakeFace) (OpenRL).
- **Libraries:** Hugging Face transformers, PyTorch, ONNX Runtime, FastAPI, React, Vite, OpenCV, NumPy, scikit-learn.

References:

1. Deng, Guo, Xue, Zafeiriou. ArcFace: Additive Angular Margin Loss for Deep Face Recognition. CVPR 2019.
2. Guo, Deng, Lattas, Zafeiriou. Sample and Computation Redistribution for Efficient Face Detection (SCRFD). ICLR 2022.
3. Zhu et al. WebFace260M: A Benchmark Unveiling the Power of Million-Scale Deep Face Recognition. CVPR 2021.
4. Dosovitskiy et al. An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR 2021.
5. Huang, Ramesh, Berg, Learned-Miller. Labeled Faces in the Wild. UMass Amherst TR 07-49, 2007.
6. Song, Huang, Dong, Tu. Robustness and Generalizability of Deepfake Detection: A Study with Diffusion Models. arXiv:2309.02218, 2023.
7. Rothe, Timofte, Van Gool. Deep Expectation of Real and Apparent Age from a Single Image Without Facial Landmarks (IMDB-WIKI). IJCV 2018.
8. Rombach et al. High-Resolution Image Synthesis with Latent Diffusion Models. CVPR 2022.

## License

Code: [MIT](LICENSE). The InsightFace model weights the app downloads are for non-commercial research use only.
