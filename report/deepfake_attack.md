# Deepfake attacks against an enrolled person

Generated 2026-12-09T17:47:56+00:00 by `scripts/deepfake_attack.py` (seed 1234). Target identity 11 (Cody Kandarian, 1 enrolment embedding(s), consented). T_SIM 0.35, T_FAKE 0.9. Swap model inswapper_128.onnx, sha256 e4a3f08c753cb72d...

Genuine baseline: Cody's own selfie through /verify -> ACCEPT, sim 0.9895, P(fake) 0.0913.

Genuine baseline: first frame of the head-turn video through /verify -> ACCEPT, sim 0.8278, P(fake) 0.0714.

## A. Cody's face (source: enrolment selfie) swapped onto LFW photos (/verify)

| set | n | ACCEPT | REJECT_FAKE | REJECT_MISMATCH | NO_FACE | sim >= T_SIM | of those P(fake) >= 0.90 | >= 0.87 | mean sim | mean P(fake) |
|---|---|---|---|---|---|---|---|---|---|---|
| swapped | 50 | 43 | 7 | 0 | 0 | 50 | 7 | 12 | 0.889 | 0.58 |
| control (un-swapped) | 50 | 0 | 4 | 46 | 0 | 0 | 0 | 0 | 0.018 | 0.489 |

## A2. Cody's face (source: first frame of the head-turn video, NOT the enrolment photo) swapped onto the same LFW photos (/verify)

| set | n | ACCEPT | REJECT_FAKE | REJECT_MISMATCH | NO_FACE | sim >= T_SIM | of those P(fake) >= 0.90 | >= 0.87 | mean sim | mean P(fake) |
|---|---|---|---|---|---|---|---|---|---|---|
| swapped | 50 | 43 | 7 | 0 | 0 | 50 | 7 | 12 | 0.74 | 0.531 |
| control (un-swapped) | 50 | 0 | 4 | 46 | 0 | 0 | 0 | 0 | 0.018 | 0.489 |

## C. DeepFakeFace 'insight' swaps of strangers vs Cody (/verify)

| set | n | ACCEPT | REJECT_FAKE | REJECT_MISMATCH | NO_FACE | sim >= T_SIM | of those P(fake) >= 0.90 | >= 0.87 | mean sim | mean P(fake) |
|---|---|---|---|---|---|---|---|---|---|---|
| swapped | 100 | 0 | 44 | 37 | 19 | 0 | 0 | 0 | -0.015 | 0.842 |

## B. Video deepfake + liveness (injected stream)

52 frames at 300 ms; login window 26 frames; 27 start offsets x 10 challenges = 270 exhaustive evaluations, plus 40 random trials (seed 1234, same challenges/offsets for both versions).

| frames | eval | n | ACCEPT | REJECT_LIVENESS | REJECT_FAKE | REJECT_MISMATCH | NO_FACE | live | mean P(fake) | mean sim_min |
|---|---|---|---|---|---|---|---|---|---|---|
| original | exhaustive | 270 | 27 | 163 | 0 | 80 | 0 | 36 | 0.076 | 0.474 |
| original | random | 40 | 3 | 29 | 0 | 8 | 0 | 4 | 0.075 | 0.505 |
| swapped | exhaustive | 270 | 36 | 234 | 0 | 0 | 0 | 36 | 0.083 | 0.808 |
| swapped | random | 40 | 4 | 36 | 0 | 0 | 0 | 4 | 0.082 | 0.823 |

Challenge/offset cases the ORIGINAL recording passes liveness on: 36. Original decisions {'ACCEPT': 27, 'REJECT_MISMATCH': 9}; swapped decisions {'ACCEPT': 35, 'REJECT_LIVENESS': 1} (swapped live 35).

- per-frame P(fake), original: mean 0.085, median 0.079, max 0.148; frames >= T_FAKE: 0/52
- per-frame P(fake), swapped: mean 0.164, median 0.093, max 0.726; frames >= T_FAKE: 0/52

<!-- hand-written analysis below; kept when the script re-renders the tables -->

## Method

Reproduce with `cd backend && uv run python ../scripts/deepfake_attack.py` (defaults: 50 targets, 40 random trials, seed 1234, 962 s on 2 CPU cores, plus model loading). The proposed Makefile target is `deepfake-attack: cd backend && uv run python ../scripts/deepfake_attack.py`.

- **Who is attacked:** identity 11 (Cody Kandarian, project author, consented) in `data/faceguard.db`. The DB is opened read-only and its stored embedding(s) are combined with `make_template`, the same way `store.get_template` does it. The template holds one embedding (from the enrolment selfie), so the selfie scores sim 0.99 against it.
- **Swap model:** InsightFace `inswapper_128.onnx`, downloaded from `https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx`. Its sha256 `e4a3f08c...16af` matches the Hugging Face LFS etag. The target face comes from FaceGuard's own SCRFD main-face selection. The source identity is the ArcFace (w600k_r50) embedding of the source photo. **This is the same recogniser FaceGuard verifies with**, so the swap writes in exactly the identity the verifier looks for (worst case for the similarity check, and realistic, since inswapper is the most common open-source swapper).
- **A / A2 (/verify):** 50 random LFW people, excluding the 10 enrolled celebrities, one random photo each (seed 1234; 1 photo with no detectable face was skipped and replaced). Each swap is JPEG-encoded (q90) and passed to `FaceGuardPipeline.verify`, the code behind `/verify`. In A the source is the enrolment selfie. In A2 it is the first frame of the head-turn video. A2 is the more realistic attacker, who has a photo of the victim but not the enrolment image itself. As a control, the un-swapped target photos are verified against Cody too.
- **B (/login, Level-3 simulation):** `cody_headturns.mov` is sampled every 300 ms with ffmpeg and downscaled to 360x640, giving 52 frames (the reference `l2_video_replay.json` has 53). The yaw trace matches the reference (r = 0.995, mean |diff| 2.9 deg). Cody's selfie face is swapped onto every frame; all 52 frames had a face to swap. Each frame is analysed with the pipeline's own `_analyze_frame`, and the ViT is run on every face. A login window of 26 frames (1.5 s hold + 2 x 3 s steps) is then rebuilt like `analyze_sequence`: P(fake) is the max over the window's 3 most frontal frames, and frame motion is computed on the window's crops. The window goes through `attack_sim.evaluate_frames`, which calls `app.ml.login.evaluate_login`. A check against a fresh `analyze_sequence` on the first window gave identical P(fake) and motion. Evaluations: every challenge (10) x every start offset (27) = 270, plus 40 random (challenge, offset) trials from `random.Random(1234)`. The original frames get the identical evaluation.
- **C:** the 100 DeepFakeFace `insight.zip` fakes from `scripts/download_data.py`'s seed-1234 sample (strangers) through `/verify` against Cody's template.
- LFW and the DFF sample were not present in the shared `data/`. They were fetched with `scripts/download_data.py` into `data/deepfake_attack/dl/` (LFW sha256 verified). All generated images and frames are kept in `data/deepfake_attack/` (gitignored); none are in this report. The figure `figures/deepfake_pfake_hist.png` is a histogram only.

## Findings

**Headline: the deepfake detector does not stop deepfakes of an enrolled user.**

1. **Image swaps (A):** 50/50 swaps match Cody (sim 0.83 to 0.92 with the selfie source; 0.69 to 0.79 with the video-frame source; T_SIM is 0.35). The detector catches only **7/50 (14%)** at T_FAKE 0.90, so **43/50 (86%) are ACCEPTED**. At T_FAKE 0.87 it catches 12/50 (24%), so 38/50 are still accepted. A2 gives the same counts (7 and 12 caught; 5 of the 7 targets are the same), so the result does not depend on using the enrolment photo.
2. **What the detector reacts to:** P(fake) of a swap correlates r = 0.61 with P(fake) of the *un-swapped* LFW photo, and swapping raises it by only +0.09 on average. 5 of the 7 catches are on targets whose original photo already scores >= 0.7 (5/20 caught), against 2/30 for the rest. The un-swapped LFW photos themselves are flagged 4/50 (8%). So most "catches" come from the low-resolution, old news-photo style of LFW, which the README already notes the detector over-flags, and not from swap artefacts.
3. **Video deepfake through the liveness challenge (B):** **0 of 310 sequences were REJECT_FAKE.** The 3 most frontal frames the login detector looks at are where the swap is cleanest: P(fake) about 0.08, the same as the genuine video (0.076 vs 0.083 mean). Even the highest single swapped frame (0.73, a near-profile frame at yaw -86) is below 0.87, and no frame of either version reaches 0.90. Liveness passes in the same 36/270 cases for both versions, because the swap keeps the head pose. The swap then *helps* the attacker: worst-frame similarity rises from 0.47 to 0.81 on average. It also fixes the 9 matching-challenge cases where the genuine video failed with REJECT_MISMATCH (frames 43 to 46 of the recording have sim 0.29 to 0.47; after the swap, 0.71 to 0.82). Result: **36/270 exhaustive and 4/40 random deepfake logins are ACCEPTED, against 27/270 and 3/40 for the genuine recording.** The only thing that stops this attack is the random challenge (it passes only when the recorded moves happen to match the prompt and its timing). The detector contributes nothing.
4. **Strangers (C):** 0/100 DeepFakeFace swaps of strangers are accepted: 44 REJECT_FAKE, 37 REJECT_MISMATCH (max sim 0.13), 19 NO_FACE. This is why earlier tests looked safe: every fake was already rejected by face matching, so the detector was never the deciding check.

## Failure cases and why

- *Which got through:* every image swap with P(fake) < 0.90 (43/50), and every video window whose challenge matched the recording's moves (36). The accepted swaps are spread across the full P(fake) range down to 0.08 (see the figure). It is not a matter of a few borderline cases that a slightly lower threshold would fix.
- *Why:* (a) domain shift. The detector was fine-tuned on DeepFakeFace (512x512 IMDB-WIKI photos and their swaps, with stretched-crop shortcuts deliberately randomised away). These swaps are applied to LFW (250x250 JPEG) and to phone-video frames, so its in-domain AUC of 0.95 does not carry over. (b) inswapper produces a 128x128 face that is blended back in, so on a frontal, well-lit face it leaves few artefacts the ViT can see. (c) The login detector only looks at the 3 most frontal frames, which is exactly where swaps look best. Profile frames are where artefacts show up (P(fake) up to 0.73), but they are never checked.
- *Limits of this test:* one victim, one swap model (no diffusion or reenactment models), 50 image targets, one 16 s recording. Frames are injected digitally (Level 3), with no screen re-capture. The B comparison is paired (same challenges and offsets), so the difference between versions is down to the swap alone.
- *Implication for the assignment requirement "reject AI-generated deepfake images and videos":* the current system rejects deepfakes of strangers (through face matching) and DFF-style fakes in-domain. It does **not** reliably reject a face-swap deepfake of an enrolled user, as an image (86% accepted) or as a video that passes liveness. Possible mitigations, for the coordinator to decide (no app code or thresholds were changed here): run the ViT on all or the most-turned frames, not only the frontal ones; fine-tune on inswapper swaps of LFW and webcam-style frames; add a temporal-consistency check over the sequence.
