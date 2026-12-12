# FaceGuard: final presentation run sheet (9:00 hard stop)

Slides about 4:00, live demo about 4:30, buffer and Q&A handoff about 0:30. Both of us speak in both halves.
**C** = Cody Kandarian, **R** = Raleigh Tognela. Cody drives the laptop for the demo; Raleigh holds the phone and is the timekeeper.

Every number below comes from the repo (README.md, report/attack_sim.md, report/milestone2_full.pdf, `make evaluate`, `make preflight`). Don't round them up.

---

## Part 1: slides (0:00 to 4:00)

| Time | Slide | Who | What to say (1 to 2 sentences, no more) |
|---|---|---|---|
| 0:00 | 1. Title | C | "We're Cody and Raleigh. FaceGuard is a face login that checks three things: that it's the right person, that the image is real, and that a live person is in front of the camera." |
| 0:15 | 2. A photo can unlock face login | C | "A face matcher only asks whether this face looks like the enrolled one, so a printed photo, a phone screen, a replayed video or a deepfake of you all score as 'you'. In our photo-attack simulations the photos matched their owner at about 0.8, more than double our 0.35 threshold." |
| 0:40 | 3. Three checks | C | "Each login records 25 webcam frames over 7.5 seconds. SCRFD finds the face; ArcFace matches it against the enrolled template; the ViT detector and a face-swap head score the 3 most frontal and 3 most turned frames; and head pose checks the random challenge. Any check failing rejects." |
| 1:10 | 4. How the models work | R | "ArcFace turns a 112-pixel face into 512 numbers and we compare them with cosine similarity; we picked 0.35 on 6,000 LFW pairs, where it gives 0 false accepts and 1% false rejects. The detector is a ViT-B/16: the 224-pixel crop is cut into 196 patches, so it can learn blending seams, over-smooth skin and lighting that doesn't match, from 1,500 real and fake DeepFakeFace pairs. The swap head is a small classifier on the ViT's features, trained on face swaps of 763 people who aren't enrolled." |
| 1:55 | 5. Detection results | R | "The downloaded detector was at chance on DeepFakeFace, AUC 0.55; fine-tuned, it reaches 0.95 on 469 held-out faces. At our 0.90 threshold it catches about half the fakes (52%) while flagging 4.8% of real photos, and the swap head adds 0.975 AUC on face swaps of unseen people at 1% false positives." |
| 2:25 | 6. Liveness challenge | C | "The server picks two random head moves, like 'turn left, then look up', and each has to happen in order while its prompt is on screen: past 20 degrees for a turn, 15 for up or down. A flat photo can't turn its head, and near-identical frames get rejected as static." |
| 2:50 | 7. Attacks tested | R | "Every photo and replay attack in simulation was stopped, 0 of 100, mostly by liveness and some by the fake check; deepfakes of strangers were never accepted, 0 of 100. Replaying Cody's real head-turn video got in 9 of 280 times, and deepfakes of an enrolled user are the weak spot: 23 of 50 swapped photos and 7 of 270 swapped videos got in." |
| 3:25 | 8. Where it breaks, and why | C | "A face swap copies the identity, so matching can't help, and our detector catches about half of them. Real webcam faces score 0.83 to 0.89 against the 0.90 fake threshold, so a genuine user can be rejected. A replay gets in only when it happens to match the random challenge, and a virtual camera skips the webcam entirely." |
| 3:50 | 9. Live demo | R | "Let's try it live. We need one volunteer who isn't enrolled." |

Slide 9 stays up during the demo, or switch to the browser at 3:55.

---

## Part 2: live demo (4:00 to 8:30)

Browser: Chrome, http://localhost:5173, full screen, tabs **Log in · Enroll · Verify · Identities**. Terminal open in `~/Developer/faceguard` (for step 3).

The rubric wants the fake and the real recording to be **of the person you just enrolled**, so every attack below targets the volunteer. Cody's own selfie and video are only the fallback.

### 4:00 to 5:15 (1) Enroll a new volunteer (C drives, R records)
1. Click the **Enroll** tab and type the volunteer's name in **Name** (first name plus surname initial, e.g. "Maya R.").
2. Under **Face photos**, click **Webcam**, then **Capture photo** 4 times. Between shots ask them to look straight, then tilt slightly. The hint reads "4 selected. Good."
3. Click **Enroll**.
4. **While C enrolls, R uses the phone to take one photo of the volunteer facing it, then a 10-second video of them turning left, right, up and down.** These are the "pre-recorded real" for steps 4 and 5. Ask their consent first; delete both afterwards.
- R: "Each photo is checked for a face and screened by the deepfake detector. Accepted photos are averaged into one face template."
- If a photo shows **Rejected**, read out the reason, capture one more and enroll again under a slightly different name (a duplicate name fails).

### 5:15 to 6:00 (2) Volunteer logs in (C drives, volunteer acts)
1. Click the **Log in** tab and pick the volunteer in **I am** (the newest entry, at the bottom).
2. Tick **Test mode** and set **Attempt type** to "Genuine: live person".
3. Click **Start face login**. Tell the volunteer: "Look straight first, then do what the arrow says, then come back to the centre." It takes about 7.5 s.
- C points at the result: "Accepted. Similarity is above 0.35 in every frame, P(fake) is low, and both steps passed in order." Then click **Log out**.

### 6:00 (3) Start the deepfake of the volunteer (C, 5 seconds)
In the terminal run:
```
make volunteer-fake NAME="Maya R."
```
It takes the most frontal frame of the login you just did, swaps the volunteer's face onto 8 photos of strangers, scores each through the real pipeline and opens a Finder window with `DEMO_fake.jpg`. It runs in about 20 s, while you do steps 4 and 5. Leave it running; don't wait for it.

### 6:00 to 6:40 (4) Pre-recorded real, photo (R holds the phone, C drives)
1. **Attempt type** "L1: photo on a screen", **I am** = the volunteer.
2. Click **Start face login**. R holds the photo of the volunteer (full brightness) in front of the camera and tilts it when the prompts appear.
- R: "This is a real photo of them, and it matches. But a flat photo can't turn its head." Point at the result: "**REJECT_LIVENESS**: similarity is high, but the head angle never crossed the line."
- **REJECT_FAKE** also happens (7 of 60 simulated photo attacks). That's a correct reject; say which check stopped it.

### 6:40 to 7:20 (5) Pre-recorded real, video replay (R holds the phone)
1. **Attempt type** "L2: replayed video", **I am** stays the volunteer.
2. Click **Start face login**; R presses play on the volunteer's head-turn video as soon as "Look straight at the camera" appears.
- R: "This one has real head movement. But the challenge is random and timed, so the recording has to make the right moves in the right order while each prompt is on screen." Point at the result: "**REJECT_LIVENESS**, with the step that wasn't completed in time."

### 7:20 to 8:10 (6) Pre-recorded fake: deepfake of the volunteer (C drives)
1. Look at the terminal: it prints how many of the 8 fakes were rejected and which file is `DEMO_fake.jpg`.
2. Click the **Verify** tab, set **Claimed identity** to the volunteer, click **Upload file**, choose `DEMO_fake.jpg` from the Finder window, click **Verify**.
- C: "This is a face swap of our volunteer onto a stranger's photo, made a minute ago. The similarity is high, so to the matcher it *is* them; the deepfake check rejects it as fake." Then say the terminal's count honestly, e.g. "It caught 5 of the 8 we made; face swaps of an enrolled person are our weak spot."
- If the script printed "None were caught", upload one anyway and say so, then run the fallback below.

**Fallback deepfake (stock face swap, Verify tab):** keep any **Claimed identity**, upload `data/fakes/fake/insight_36_3176236_1955-11-27_2007.jpg`. Expected **REJECT_FAKE**, P(fake) 0.951. It's not of the volunteer, so say it's a backup.

Backups, all checked through the real pipeline (`app.ml.pipeline`, fine-tuned detector, T_FAKE 0.90). All are in the held-out evaluation set, which the detector never trained on.

| File in `data/fakes/fake/` | Generator | P(fake) | Decision |
|---|---|---|---|
| `insight_36_3176236_1955-11-27_2007.jpg` | InsightFace face swap | 0.951 | REJECT_FAKE |
| `insight_89_39196689_1995-02-09_2015.jpg` | InsightFace face swap | 0.951 | REJECT_FAKE |
| `text2img_78_37791678_1961-01-08_1988.jpg` | SD v1.5 text-to-image | 0.948 | REJECT_FAKE |

**Fallback real recordings:** if R didn't get a photo or video of the volunteer, use Cody's selfie and head-turn video with **I am** = Cody Kandarian, and say it's the fallback.

## 8:30 to 9:00 Buffer and Q&A handoff
R: "To sum up: identity, real image and liveness are all checked on every login. Photo attacks are solid, replay and unseen deepfakes are the open problems. Questions?" If you're running behind, skip the fallback deepfake and go straight to this line at 8:30.

---

## If an attack gets through (say it, don't hide it)
- **Replay accepted:** "That one got through, and it's the known weakness. The recording only has one head-move order, so it matches about 1 of our 10 possible challenges. When it does match and playback starts at least 1.2 s after the prompts, our simulation passes it every time. With the yaw gate, Cody's real recording got in 9 of 280 times (3.2%). The fix is three-step challenges (24 orders, 0 of 432 in our test), tighter windows and a screen-artifact detector." Then run step 6 so a second attack is shown detected.
- **Photo accepted** (never happened in 0/60 L1 simulations): "That's a liveness false accept. The tilt must have read as a head turn past 20 degrees." Show the liveness chart, then run step 6.
- **Deepfake image accepted:** "Face swaps of an enrolled person are our weak spot: in our test 23 of 50 got in, because the swap copies the identity and the detector catches only about half." Then upload another `fake_XX.jpg` the terminal marked REJECT_FAKE, or the fallback file.
- **Volunteer rejected:** read out the decision. REJECT_LIVENESS: "the turn wasn't far enough in time", so retry once and turn further. REJECT_MISMATCH: "lighting changed between enrollment and login", so retry once. Don't spend more than one retry.

---

## Pre-demo checklist

### Night before
- [ ] `git pull` on main and `make test` green.
- [ ] Models present: `data/models/models/buffalo_l/` (det_10g, w600k_r50, 1k3d68 .onnx) and `data/models/detector-dff-ft-lowres/` (config.json, model.safetensors). No Wi-Fi is needed on the day: everything runs locally.
- [ ] `make dev`, then `make preflight` shows 0 fail with the backend and frontend reported **PASS**.
- [ ] **Identities** tab: delete every rehearsal volunteer, so only the 10 LFW people and Cody remain.
- [ ] Face-swap model present: `data/models/inswapper_128.onnx` (needed by `make volunteer-fake`).
- [ ] Rehearse the volunteer deepfake once end to end: enroll, log in, `make volunteer-fake NAME="..."`, upload `DEMO_fake.jpg` on Verify.
- [ ] Full rehearsal with a stopwatch: slides at 4:00 or less, demo at 4:30 or less.
- [ ] Phone: camera ready for the volunteer's photo and video; Cody's selfie and head-turn video favourited as the fallback; auto-lock off, Do Not Disturb on.
- [ ] Confirm the backup fake files exist: `ls data/fakes/fake/insight_36_* data/fakes/fake/insight_89_* data/fakes/fake/text2img_78_*`.

### 15 minutes before
- [ ] Laptop on power, other apps closed (Zoom, FaceTime, Photo Booth, Teams: anything holding the camera).
- [ ] `make dev`, wait for "Application startup complete", then run `make preflight`. It warms the server with one `/api/detect` call so the first live inference isn't slow.
- [ ] Chrome at http://localhost:5173. Camera permission is **Allow** (lock icon > Camera). Open the Log in tab, click Start once and Cancel to confirm the preview shows.
- [ ] Do one genuine login as Cody and log out, which also warms the login path.
- [ ] **Test mode** ticked, so the Attempt type list and the Recent attempts table are visible.
- [ ] Lighting: face lit from the front, no bright window behind the chair.
- [ ] Phone brightness at max, camera app open.
- [ ] Terminal open in `~/Developer/faceguard` for `make volunteer-fake`.
- [ ] Finder window open at `data/fakes/fake/` for the fallback upload.
- [ ] After the demo: delete the volunteer on **Identities**, their photo and video on the phone, and `data/volunteer_fake/`.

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
