# Swap head: a trained face-swap detector on the ViT's features

Agent A10, branch `agent/a10-swapdetector`. Goal: close the gap in `report/deepfake_attack.md`,
where inswapper face swaps of the enrolled user got past the fine-tuned ViT, without rejecting
genuine users. Numbers come from `report/swap_detector.json` (training, held-out test, per-frame
checks) and `report/swap_detector_eval.json` (before/after attacks, genuine logins, latency).

## Method

- **Model.** A logistic-regression head (sklearn, standardized inputs, C = 0.001) on frozen features
  from the deployed fine-tuned ViT-B/16 (`data/models/detector-dff-ft-lowres`, fine-tuned from
  `prithivMLmods/Deep-Fake-Detector-v2-Model`, which is built on `google/vit-base-patch16-224-in21k`).
  Features: the CLS token and the mean patch token after transformer blocks 4, 6, 8, 10 and 12
  (7680-d). Feature sets and C were chosen on validation: mid-layer features beat CLS-12 alone,
  with val TPR at 1% FPR of 0.44 against 0.15. The head reuses the ViT forward pass the app already
  runs (`output_hidden_states`), so it adds about 1 ms per crop.
- **Combination.** `P(fake) = max(p_vit, cal(p_swap))`. `cal` is monotone and maps the head's threshold
  `t_swap` onto T_FAKE 0.90, so REJECT_FAKE fires when either model fires at its own calibrated
  threshold. `t_swap = 0.9143` is set to 1% FPR on validation real crops, all degradations included.
  1% per frame, not 5%, because login takes the max over 6 frames.
- **Login.** With the head loaded, the 3 most frontal frames are scored plus the
  `FACEGUARD_LOGIN_FAKE_TURNED_FRAMES` (default 3) most turned frames, in one batched pass.
  Swaps show their artefacts on turned frames.
- **Fallback.** A missing or corrupt artifact logs a warning and gives the old behaviour exactly. The
  head is only used when `FACEGUARD_SWAP_DETECTOR=1`, and it is **off by default** (see the
  recommendation).

## Data and splits (no images of Cody used for training)

`make train-swap-detector` uses `scripts/train_swap_detector.py swaps|features|train|checks`. Each
target photo appears as both a real and an inswapper_128 swap (paired design), with the source face
taken from a *different* person in the same split, so photo style cannot separate the classes.
Targets are LFW originals; LFW upscaled 2.2x with sharpening and sensor noise (`lfw_up`, a
webcam-sized face, about 1/3 of LFW targets); and DeepFakeFace (IMDB-WIKI) reals. Both classes get one
q90 JPEG. Each crop is also scored under 2 seeded degradations: (low resolution + JPEG) and
(blur + noise + colour + JPEG + flip). The real and the swap of a pair get identical parameters. The
data is split by person (hash of LFW name / IMDB-WIKI id), and enrolled identities are excluded.

| split | pairs | groups (people) | crops incl. degradations |
|---|---|---|---|
| train | 763 | 763 | 4578 |
| val | 235 | 235 | 1410 |
| test | 225 | 225 | 1350 |

## Results

Held-out **test** split (unseen people), threshold t_swap from val:

| | AUC | FPR (reals) | TPR (swaps) |
|---|---|---|---|
| swap head, clean crops | 0.975 | 0.9% | 60.9% |
| swap head, all degradations | 0.931 | 1.0% | 42.2% |
| existing ViT at T_FAKE 0.90, clean | 0.658 | 7.6% | 21.3% |
| ViT OR head, clean | - | 8.4% | 66.2% |

Before (app as on main) vs after (head on, 3 frontal + 3 turned frames), run with
`FACEGUARD_SWAP_DETECTOR=1 uv run python ../scripts/eval_swap_detector.py --turned 0 3` (1804 s),
using the same seeds, challenges and offsets as `deepfake_attack.py` and the current 2-step liveness default:

| attack / check set | before | after |
|---|---|---|
| A: Cody selfie swapped onto 50 LFW photos, ACCEPTED | 43/50 | **23/50** |
| A2: video-frame source, ACCEPTED | 43/50 | **28/50** |
| A control: 50 un-swapped LFW photos, REJECT_FAKE | 4/50 | 4/50 |
| B: swapped head-turn video, exhaustive (270), ACCEPT / REJECT_FAKE | 14 / 0 | **7 / 160** |
| B: swapped video, 40 random trials, ACCEPT / REJECT_FAKE | 2 / 0 | **1 / 29** |
| B: ORIGINAL video control, exhaustive ACCEPT (max P(fake)) | 8 (0.078) | 8 (0.424) |
| B: ORIGINAL video control, random ACCEPT | 1 | 1 |
| B with head but frontal frames only (turned=0): swapped exhaustive ACCEPT / REJECT_FAKE | 14 / 0 | 12 / 80 |
| C: DFF insight / inpainting / text2img stranger fakes, REJECT_FAKE (all 100 each, 0 accepted either way) | 44 / 44 / 56 | 51 / 46 / 56 |
| DFF reals vs Cody, REJECT_FAKE (all 300 / head-test-split 35) | 7 / 0 | 7 / 0 |
| Genuine webcam logins, attempts 4, 5, 6 (stored steps/timestamps replayed) | ACCEPT, MISMATCH*, ACCEPT | same |
| ...their sequence P(fake) | 0.148 / 0.353 / 0.250 | **0.883 / 0.889 / 0.830** |
| login latency, attempt 4 (25 frames, 960x540): total / ViT part | 8431 / 760 ms | 9688 / 1127 ms |

\*Attempt 5 claimed identity 1 and was logged as REJECT_MISMATCH. The replay reproduces every logged
decision. The B "before" accept counts (8 and 14) are lower than in `deepfake_attack.md` (27 and 36)
because the liveness yaw gate has since been merged into main.

Per-frame checks (`train_swap_detector.py checks`; frames scored by the head alone, frames >= t_swap):
genuine webcam attempts 4/5/6: **4/25, 0/25, 0/25** (means 0.71, 0.76, 0.79; max 0.974). Genuine
head-turn video: 0/52 (mean 0.28). Swapped head-turn video: 8/52 (mean 0.76). DFF reals 0/223,
LFW-test reals 0.9%.

## Caveats (honest)

1. **The head does not transfer to real webcam frames.** On Cody's genuine webcam frames it scores
   0.71 to 0.79 on average, about the same as swapped frames (0.76 to 0.87). Frontal genuine webcam
   frames average 0.66 to 0.76 and turned ones 0.84 to 0.89. 4 of 75 genuine webcam frames exceed
   t_swap. The 3 genuine logins only stay ACCEPTed because the 6 scored frames happened to miss those
   4 frames: sequence P(fake) 0.83 to 0.89, against T_FAKE 0.90. That margin is far too thin. The cause is
   domain shift: no webcam footage of anyone other than Cody was available for training, and the
   upscaled-LFW proxy did not cover it. The genuine *phone video* (0.28) and DFF/LFW reals are fine.
2. In-domain only. The same swapper (inswapper_128) was used for training and testing. Other swappers
   (SimSwap, FaceFusion, diffusion or reenactment) are untested.
3. Small genuine sample: 3 webcam logins, 1 video, 1 person. Thresholds were NOT tuned on them.
4. `t_swap` (1% per frame on val) is calibrated on LFW/DFF reals. It is not a per-sequence FPR guarantee.

## Recommendation

**Merge the code, keep the feature OFF (default `FACEGUARD_SWAP_DETECTOR=0`). Do not enable it for
the demo.** With the flag off and no artifact, the app is unchanged: all tests pass and the
fallback is unit-tested. It is a real improvement against the attacks: image swaps accepted 43 to
23, and video swaps accepted 14 to 7 with REJECT_FAKE 0 to 160 of 270, with no lost genuine accepts
on the original video. But Cody's genuine webcam logins come within 0.01 to 0.07 of rejection, so
turning it on would likely reject real users on a live webcam. To ship it, add genuine webcam frames
from several consenting people (not the evaluation user) as reals, retrain with
`make train-swap-detector`, and recheck these sets.

Artifact `data/models/swap-head/swap_head.npz` sha256
`61dfd0616dd9a4401274e53940c0e08ace0665efe743d7c4f1b5e8b2494f2f12` (not in git). No face images are in report/.
