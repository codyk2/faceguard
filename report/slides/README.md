# FaceGuard slides

`index.html` plus the `img/` folder (no internet, fonts or build step needed). Keep them together. Double-click it to open it in Chrome, Safari or Firefox.

10 slides, about 4 minutes, then the live demo starts from the last slide.

## Presenting

| Key | Action |
|---|---|
| Right arrow, Space, Page Down | Next slide |
| Left arrow, Page Up | Previous slide |
| Home / End | First / last slide |
| F | Fullscreen on/off (Esc also exits) |
| N | Show/hide speaker notes at the bottom of the window |

Clickers that send Page Up/Down or arrow keys work. You can also link to a slide with `index.html#6`.

Speaker notes (who speaks, 1-3 sentences per slide) are in `<aside class="notes">` in the HTML. Press N to see them, but turn them off before mirroring the screen to the projector, because they show on the same window.

## Before presenting

The numbers on slides 4 to 9 match `report/final_demo_script.md`; change both together.

## Print to PDF

1. Open `index.html` in Chrome, then File > Print (Cmd+P).
2. Destination: Save as PDF. Margins: None. Turn on Background graphics (needed for the black title and demo slides).
3. Save. You get one slide per page.

## Where the numbers come from

- 0 / 60 photo and 0 / 40 replay: `report/attack_sim.md` (L1-static/handheld/tilt and L2-replay/unsynced, 20 trials each, 0 ACCEPT).
- AUC 0.55 to 0.95 on 469 held-out faces, 52% of fakes caught at about 5% false positives: `report/detector_ft.json`, README "Fine-tuned detector".
- About 11% full accepts for a real head-turn recording: `report/milestone2_full.html`.
- Thresholds 0.35 and 0.90: `backend/app/config.py`, README.

## Images

`img/` is made by `cd backend && uv run python ../scripts/make_slide_figures.py` from the app's own models: the face-matching crops and scores (slide 4), the ViT patch grid (slide 5) and attention-rollout heatmaps on held-out test images (slide 6). Faces are from the public LFW and DeepFakeFace datasets only. `img/figures.json` has the scores shown on the slides.
