# FaceGuard: Milestone 2 demo script (about 4 minutes)

**Before recording**
- Both servers running. Open http://localhost:5173 in Chrome at full screen.
- **Identities** tab: delete any old "Cody Kandarian" entry so you can enroll on camera.
- Phone ready with (a) your selfie open full-screen and (b) your head-turn video, paused at the start.
- Have a DeepFakeFace fake image handy for the backup shot: `data/fakes/fake/` (e.g. an `insight_...` face swap).
- Screen recorder: Cmd+Shift+5, then "Record Entire Screen" with your microphone on.

---

## Part 1: Cody, live demo (about 2.5 min)

### 1. Intro (15 s)
> "This is FaceGuard, our face login with deepfake and spoof protection. To log in you have to be the enrolled person, the image has to look real, and you have to prove you're live by following random head movements."

### 2. Enrollment (30 s)
*Enroll tab, type "Cody Kandarian", Webcam, Capture photo ×4, Enroll.*
> "First I enroll. I take four webcam photos. Each one is checked for a face and screened by the deepfake detector, and the system stores the average of their face embeddings as my template. Four images used, none rejected."

### 3. A fake fails: photo on a phone (30 s)
*Log in tab, pick "Cody Kandarian", tick Test mode, set Attempt type to "L1: photo on a screen". Click Start face login and hold the phone selfie up to the camera. Tilt it when the prompts appear.*
> "Now an attacker holds up a photo of me on a phone. The face matches me, so identity alone would let them in. But the app asks for a random sequence of head turns, and a flat photo can't turn its head."

*Point at the result:*
> "Rejected: liveness failed. You can see the similarity is high and the photo even scores as real, so liveness is what stopped it. The chart shows the head angle never crossed the 20-degree line."

### 4. A fake fails: replayed video (30 s)
*Attempt type "L2: replayed video". Click Start, then immediately play your head-turn video to the camera.*
> "A harder attack: a video of me actually turning my head. It has real movement, but the challenge is random and timed, so the recording has to make the right moves in the right order while each prompt is on screen."

*Point at the result:*
> "Rejected again: the steps didn't happen when they were asked for."

> If the replay ever gets through, say so on camera: "This one got through. That's the known weakness: a recording matches a random challenge about 1 time in 15. We cover it in our remaining work."

### 5. My real face works (30 s)
*Attempt type "Genuine: live person", phone away. Start face login and follow the prompts.*
> "Now me, live. I look straight, then follow the prompts."

*Point at the result and the signed-in view:*
> "Accepted. Similarity is well above the 0.35 threshold in every frame, the fake probability is low, and both head-turn steps passed in order and on time. I'm signed in. Log out."

### 6. Optional backup shot: a deepfake image (15 s)
*Verify tab, pick any identity, upload a DeepFakeFace face swap.*
> "And this is the deepfake detector on its own: a face-swap image is rejected as fake with a probability above 90%."

---

## Part 2: Raleigh, how it works and what's left (about 1.5 min)

### 7. The model (60 s)
> "Under the hood there are three models working on every login frame.
>
> First, **SCRFD** finds the face, and **ArcFace**, a ResNet-50 from InsightFace, turns it into a 512-number embedding. We compare it to the enrolled template with cosine similarity, and every frame must score at least 0.35, so the person can't change partway through.
>
> Second, the **deepfake detector** is a Vision Transformer, ViT-B/16. The downloaded version scored at chance on the DeepFakeFace benchmark, so we fine-tuned it on 1,500 real and fake pairs, which raised its accuracy score (ROC AUC) from 0.55 to 0.95. It runs on the three most front-facing frames, and anything at or above 0.90 is rejected as fake.
>
> Third, **liveness**. InsightFace's 3D landmark model estimates head yaw and pitch. The server issues two random steps, like 'turn left, then look up'. Each must be reached in order, past 20 degrees for a turn or 15 for up and down, while its prompt is on screen. Completely still frames are rejected outright.
>
> In our tests no photo attack got through: 0 out of 60 simulated. Replayed video is the weak spot: a real recording of Cody passed liveness 31 times out of 450 tries, about 7%."

### 8. What's left (30 s)
> "Remaining work:
> - **Close the replay gap** with three-step challenges and a detector that spots phone and monitor screens.
> - **Add blink detection** as a second liveness signal.
> - **Measure false rejections** of real users, since the 0.90 fake threshold is close to where some real photos score.
> - **Test Level 3 attacks**, meaning deepfake video fed through a virtual camera.
> - **Finish the full report** with all our physical attack results."

> "Thanks."

---

## Submission checklist (Canvas)
- [ ] GitHub link: https://github.com/codyk2/faceguard
- [ ] Demo video (this script), or screenshots of enrollment, a successful login and a rejected fake
- [ ] Models and citations: ArcFace (Deng et al., CVPR 2019), SCRFD (Guo et al., ICLR 2022), ViT (Dosovitskiy et al., ICLR 2021), Deep-Fake-Detector-v2 (Hugging Face), InsightFace buffalo_l incl. 1k3d68, DeepFakeFace (Song et al., 2023). Already in `report/milestone2.pdf`.
- [ ] Signed consent forms: Cody and Raleigh
- [ ] Brief update on remaining tasks (Part 2, step 8, or section 5 of the report)
