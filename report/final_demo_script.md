# FaceGuard: final presentation run sheet (9:00 hard stop)

Slides about 4:00, live demo about 4:30, buffer and Q&A handoff about 0:30. Both of us speak in both halves.
**C** = Cody Kandarian, **R** = Raleigh Tognela. Cody drives the laptop for the demo; Raleigh holds the phone and is the timekeeper.

Every number below comes from the repo (README.md, report/attack_sim.md, report/milestone2_full.pdf, `make evaluate`, `make preflight`). Don't round them up.

---

## Part 1: slides (0:00 to 4:00)

| Time | Slide | Who | What to say (1 to 2 sentences, no more) |
|---|---|---|---|
| 0:00 | 1. Title | C | "We're Cody and Raleigh. FaceGuard is a face login that checks three things: that it's the right person, that the image is real, and that a live person is in front of the camera." |
| 0:20 | 2. How deepfakes fool face login | C | "A face matcher only asks whether this face looks like the enrolled one, so a printed photo, a phone screen, a replayed video or an AI-generated face of you all score as 'you'. In our photo-attack simulations, the photos matched their owner with a similarity of about 0.8, more than double our 0.35 threshold, so matching alone would let them in." |
| 0:55 | 3. System pipeline | C | "Each webcam frame goes through SCRFD face detection, then ArcFace for a 512-number embedding and InsightFace head pose, plus a ViT deepfake detector and a face-swap detector on the three most frontal and three most turned frames. The decision order is no face, then fake, then mismatch, then liveness, then accept." |
| 1:30 | 4. Detection model | R | "The off-the-shelf ViT deepfake detector scored at chance on DeepFakeFace, AUC 0.548, so we fine-tuned it on 1,500 real and fake pairs and got held-out AUC 0.950. At our threshold of 0.90 it catches about half the fakes (52%) while flagging 4.8% of real LFW photos." |
| 2:05 | 5. Liveness challenge | C | "The server picks two random head moves, like 'turn left, then look up', and each one has to happen in order while its prompt is on screen: past 20 degrees for a turn, 15 for up or down. A flat photo can't turn its head, and near-identical frames get rejected as static." |
| 2:40 | 6. Attack results | R | "We tested L1 photo attacks (static, hand-held, tilted) and L2 video replays: 0 of 100 simulated attacks were accepted. Face matching on LFW is strong (AUC 0.9956, 0% false accepts, 1.07% false rejects at 0.35), and end to end the detector rejects 47% of DeepFakeFace fakes." |
| 3:15 | 7. Limitations and failure analysis | R | "Replay is the weak spot. A recording only matches one of the 10 possible challenges, but when it does and starts at least 1.2 seconds late it passes, and Cody's real multi-move recording passed 13% of challenges. The detector misses about half of in-domain fakes, and we didn't test deepfake video through a virtual camera." |
| 3:50 | 8. Thanks / live demo | R | "Let's try it live. We need one volunteer who isn't enrolled." |

Slide 8 stays up during the demo, or switch to the browser at 3:55.

---

## Part 2: live demo (4:00 to 8:30)

Browser: Chrome, http://localhost:5173, full screen, tabs **Log in · Enroll · Verify · Identities**.

### 4:00 to 5:15 (1) Enroll a new volunteer (C drives, R talks)
1. Click the **Enroll** tab and type the volunteer's name in **Name** (first name plus surname initial, e.g. "Maya R.").
2. Under **Face photos**, click **Webcam**, then **Capture photo** 4 times. Between shots ask them to look straight, then tilt slightly. The hint reads "4 selected. Good."
3. Click **Enroll**.
- R: "Each photo is checked for a face and screened by the deepfake detector. Accepted photos are averaged into one face template. That's 4 of 4 used."
- If a photo shows **Rejected**, read out the reason, capture one more and enroll again under a slightly different name (a duplicate name fails).

### 5:15 to 6:15 (2) Volunteer logs in (C drives, volunteer acts)
1. Click the **Log in** tab and pick the volunteer in **I am** (the newest entry, at the bottom).
2. Leave **Test mode** unticked, or tick it and set **Attempt type** to "Genuine: live person".
3. Click **Start face login**. Tell the volunteer: "Look straight first, then do what the arrow says, then come back to the centre." It takes about 7.5 s of recording (1.5 s straight, then 3 s per step).
- C points at the result: "Accepted. Similarity is above 0.35 in every frame, P(fake) is low, and both steps passed in order. The chart shows the head angle crossing the 20-degree line." Then click **Log out**.

### 6:15 to 7:15 (3) Attack 1: photo on a phone (R holds the phone, C drives)
1. Tick **Test mode**, set **Attempt type** to "L1: photo on a screen", and set **I am** to **Cody Kandarian**.
2. Click **Start face login**. R holds Cody's selfie (phone at full brightness) in front of the camera and tilts it when the prompts appear.
- R: "The photo matches Cody, so matching alone would let it in. But a flat photo can't turn its head." Point at the result: "**REJECT_LIVENESS**: similarity is high, but the head angle never crossed the line, or the frames were rejected as static."
- If the detector fires first you'll see **REJECT_FAKE** (that happened in 15% of hand-held and tilted photo simulations). That's also a correct reject; say which check stopped it.
- Optional, if ahead of time: R snaps the volunteer with the phone right after enrolling them and runs this same attack against their identity.

### 7:15 to 8:00 (4) Attack 2: replayed head-turn video (R holds the phone)
1. Set **Attempt type** to "L2: replayed video". **I am** stays Cody Kandarian.
2. Click **Start face login** and R presses play on Cody's head-turn video as soon as "Look straight at the camera" appears.
- R: "This one has real head movement. But the challenge is random and timed, so the recording has to make the right moves in the right order while each prompt is on screen." Point at the result: "**REJECT_LIVENESS**, with the step that wasn't completed in time." (A REJECT_FAKE is also a correct reject.)

### 8:00 to 8:30 (5) Backup attack: deepfake image (Verify tab)
Run this if attack 1 or 2 got through, or if there's time left. It's a reliable second detected attack.
1. Click the **Verify** tab, keep any **Claimed identity** (e.g. George W Bush), click **Upload file**, and choose
   `data/fakes/fake/insight_36_3176236_1955-11-27_2007.jpg` (an InsightFace face swap).
2. Click **Verify**. Expected: **REJECT_FAKE**, P(fake) 0.951 (threshold 0.90). The fake check runs before matching, so the identity you pick doesn't matter.
- C: "That's the deepfake detector on its own: a face swap gets rejected as fake before identity is even checked."

Backups, all checked through the real pipeline (`app.ml.pipeline`, fine-tuned detector, T_FAKE 0.90). All are in the held-out evaluation set, which the detector never trained on.

| File in `data/fakes/fake/` | Generator | P(fake) | Decision |
|---|---|---|---|
| `insight_36_3176236_1955-11-27_2007.jpg` | InsightFace face swap | 0.951 | REJECT_FAKE |
| `insight_89_39196689_1995-02-09_2015.jpg` | InsightFace face swap | 0.951 | REJECT_FAKE |
| `text2img_78_37791678_1961-01-08_1988.jpg` | SD v1.5 text-to-image | 0.948 | REJECT_FAKE |

Be honest about it: "These are among the clearest catches. Overall it rejects about half of these fakes (140 of 300 here; 54 had no detectable face)."

## 8:30 to 9:00 Buffer and Q&A handoff
R: "To sum up: identity, real image and liveness are all checked on every login. Photo attacks are solid, replay and unseen deepfakes are the open problems. Questions?" If you're running behind, skip step 5 and go straight to this line at 8:30.

---

## If an attack gets through (say it, don't hide it)
- **Replay accepted:** "That one got through, and it's the known weakness. The recording only has one head-move order, so it matches about 1 of our 10 possible challenges. When it does match and playback starts at least 1.2 s after the prompts, our simulation passes it every time. Cody's real recording passed 13% of challenges (11% full accepts). The fix is three-step challenges (24 orders), tighter windows and a screen-artifact detector." Then run step 5 so a second attack is shown detected.
- **Photo accepted** (never happened in 0/60 L1 simulations): "That's a liveness false accept. The tilt must have read as a head turn past 20 degrees." Show the liveness chart, then run step 5.
- **Deepfake image accepted:** "The detector catches about half of in-domain fakes at a 5% false-positive rate, so a miss like this is expected for roughly 1 in 2 fakes." Then try the next file in the table.
- **Volunteer rejected:** read out the decision. REJECT_LIVENESS: "the turn wasn't far enough in time", so retry once and turn further. REJECT_MISMATCH: "lighting changed between enrollment and login", so retry once. Don't spend more than one retry.

---

## Pre-demo checklist

### Night before
- [ ] `git pull` on main and `make test` green.
- [ ] Models present: `data/models/models/buffalo_l/` (det_10g, w600k_r50, 1k3d68 .onnx) and `data/models/detector-dff-ft-lowres/` (config.json, model.safetensors). No Wi-Fi is needed on the day: everything runs locally.
- [ ] `make dev`, then `make preflight` shows 0 fail with the backend and frontend reported **PASS**.
- [ ] **Identities** tab: delete every rehearsal volunteer, so only the 10 LFW people and Cody remain.
- [ ] Re-enroll Cody with 4 webcam photos in room-like light. The DB entry currently has 1 embedding; delete "Cody Kandarian" first, then enroll it again.
- [ ] Full rehearsal with a stopwatch: slides at 4:00 or less, demo at 4:30 or less.
- [ ] Phone: Cody's selfie in Photos (favourited), the head-turn video trimmed to start at "look straight", auto-lock off, Do Not Disturb on.
- [ ] Confirm the backup fake files exist: `ls data/fakes/fake/insight_36_* data/fakes/fake/insight_89_* data/fakes/fake/text2img_78_*`.

### 15 minutes before
- [ ] Laptop on power, other apps closed (Zoom, FaceTime, Photo Booth, Teams: anything holding the camera).
- [ ] `make dev`, wait for "Application startup complete", then run `make preflight`. It warms the server with one `/api/detect` call so the first live inference isn't slow.
- [ ] Chrome at http://localhost:5173. Camera permission is **Allow** (lock icon > Camera). Open the Log in tab, click Start once and Cancel to confirm the preview shows.
- [ ] Do one genuine login as Cody and log out, which also warms the login path.
- [ ] **Test mode** ticked, so the Attempt type list and the Recent attempts table are visible.
- [ ] Lighting: face lit from the front, no bright window behind the chair.
- [ ] Phone brightness at max, selfie and video open and paused.
- [ ] Finder window open at `data/fakes/fake/` for the backup upload.

---

## Failure recovery

| Symptom | Fix |
|---|---|
| Camera preview black or "Camera unavailable" | Close other camera apps. Chrome lock icon > Camera > Allow, then reload. macOS: System Settings > Privacy & Security > Camera > Chrome on. |
| "Could not start the login" / "Login request failed" / identities won't load | Backend is down. Ctrl-C, then `make backend`; the models load in about 10 to 20 s. Run `make preflight` to warm it, then click **Try again**. |
| Genuine login (you or the volunteer) rejected as **suspected fake** | The face-swap detector is on and genuine webcam frames score close to its threshold (0.83 to 0.89 vs 0.90). Say so honestly (it is our known false-reject risk), retry once facing a bright light. If it repeats: Ctrl-C the backend, restart with `FACEGUARD_SWAP_DETECTOR=0 make backend`, and continue. |
| First login or enroll is very slow | Cold models. Run `make preflight` (warms the server), or do one throwaway login. While you wait, talk through the pipeline slide. |
| **NO_FACE** | Not enough light, or the face is too small (min 60 px). Move closer, light from the front, keep the face in the oval during "Look straight". |
| Genuine user gets **REJECT_LIVENESS** "step N not completed" | Turn further (past 20 degrees) while the prompt is still showing, then come back to centre, and start facing straight. Retry once. |
| Genuine user gets **REJECT_MISMATCH** | Lighting or angle differs from enrollment. Retry facing straight. If it fails again, delete the identity and re-enroll in the same light. |
| Enroll photo **Rejected** as fake | Happens to about 5% of real photos (P(fake) at or above 0.90). Retake in better light and capture an extra photo. |
| "Enrollment failed" (name exists) | Use a different name, or delete the old entry on **Identities**. |
| Page shows "Welcome, ..." instead of the login form | A session is still signed in: click **Log out**. |
| Backup fake shows NO_FACE or below 0.90 | Use the next file in the table above. |
| Port 8000 or 5173 already in use | `lsof -i :8000` (or :5173), kill the old process, then `make dev`. |
| Backend restarts in the middle of the demo | `make backend` runs with `--reload`, so don't edit or save repo files during the demo. |
| Frontend down but backend up | `make frontend`, then reload the tab. |

## Commands used for the numbers in this sheet
- `make preflight` (scripts/preflight.py): model, DB and server checks plus warm-up timings.
- Backup fakes: the 300-image held-out set (`download_data.py --only fakes`, seed 1234; same files as `data/fakes/fake/`) run through `load_pipeline().analyze()`. 246 had a face, 140 scored P(fake) at or above 0.90 (insight 43, text2img 56, inpainting 41). The file names and scores agree with `report/inference_test_ft.txt`.
- Attack numbers: `report/attack_sim.md` (`make attack-sim`), `report/milestone2_full.pdf`. Detector numbers: README.md "Fine-tuned detector".
