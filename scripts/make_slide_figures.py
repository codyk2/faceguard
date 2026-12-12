"""Make the images for the "how the models work" slides (report/slides/img/).

Usage (from backend/):  uv run python ../scripts/make_slide_figures.py

Every image and number comes from the app's own models and preprocessing:
  match_input.jpg, match_a.jpg, match_b.jpg, match_c.jpg
      an LFW photo with the SCRFD box, and the 112x112 aligned crops ArcFace sees for
      two photos of one person and one of another person (cosines in figures.json)
  vit_patches.png
      the ViT's 224x224 input crop with its 14x14 grid of 16-px patches
  heat_real.png, heat_swap.png, heat_t2i.png
      attention rollout (Abnar & Zuidema 2020) of the fine-tuned ViT over the crop: where
      the model's attention flows from the classification token. One real DeepFakeFace
      photo and two held-out fakes; P(fake) is the app's decision score (ViT, plus the swap
      head when it is enabled).
Faces are from the public LFW and DeepFakeFace (IMDB-WIKI) datasets only.
"""
from __future__ import annotations

import json

import _common as C
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

OUT = C.ROOT / "report" / "slides" / "img"
LFW = C.LFW_DIR
FAKES = C.FAKES_DIR
MATCH = [("George_W_Bush", 1), ("George_W_Bush", 2), ("Tony_Blair", 1)]
SWAP_FAKE = "insight_36_3176236_1955-11-27_2007.jpg"
T2I_FAKE = "text2img_78_37791678_1961-01-08_1988.jpg"
N_REAL_CANDIDATES = 40


def lfw(name: str, i: int) -> np.ndarray:
    return cv2.imread(str(LFW / name / f"{name}_{i:04d}.jpg"))


def save_rgb(img: Image.Image, name: str) -> None:
    img.save(OUT / name, quality=92)


def rollout(model, pixel_values: torch.Tensor) -> np.ndarray:
    """Attention rollout -> (14, 14) map in [0, 1]."""
    with torch.no_grad():
        att = model(pixel_values=pixel_values, output_attentions=True).attentions
    n = att[0].shape[-1]
    r = torch.eye(n)
    for a in att:
        a = a[0].mean(0).cpu()
        a = a + torch.eye(n)
        a = a / a.sum(-1, keepdim=True)
        r = a @ r
    m = r[0, 1:].reshape(14, 14).numpy()
    m = (m - m.min()) / (m.max() - m.min() + 1e-8)
    return m


def overlay(crop: Image.Image, m: np.ndarray) -> Image.Image:
    base = np.asarray(crop.resize((448, 448), Image.BICUBIC)).astype(np.float32)
    heat = cv2.resize(m.astype(np.float32), (448, 448), interpolation=cv2.INTER_CUBIC)
    heat = cv2.GaussianBlur(np.clip(heat, 0, 1), (0, 0), 10)
    lo = np.percentile(heat, 70)  # show only the top 30% of attention
    heat = np.clip((heat - lo) / (heat.max() - lo + 1e-8), 0, 1)
    color = np.zeros_like(base)
    color[...] = (255, 40, 0)
    alpha = (0.7 * heat)[..., None]
    out = base * (1 - alpha) + color.astype(np.float32) * alpha
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def main() -> int:
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    from app.ml.pipeline import load_pipeline
    from app.ml.verifier import cosine_similarity

    OUT.mkdir(parents=True, exist_ok=True)
    pipe = load_pipeline()
    pre = pipe.preprocessor
    facts: dict = {"detector": pipe.detector_name}

    # ---- face matching
    dets, embs = [], []
    for name, i in MATCH:
        img = lfw(name, i)
        d = pre.detect(img)
        dets.append((img, d))
        embs.append(pipe.verifier.embed(d.aligned_crop))
    img0, d0 = dets[0]
    vis = Image.fromarray(cv2.cvtColor(img0, cv2.COLOR_BGR2RGB))
    b = d0.face_box
    draw = ImageDraw.Draw(vis)
    draw.rectangle([b.x1, b.y1, b.x2, b.y2], outline=(0, 0, 0), width=4)
    for x, y in d0.kps:
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(255, 255, 255), outline=(0, 0, 0), width=2)
    save_rgb(vis, "match_input.jpg")
    for k, (_, d) in zip("abc", dets):
        crop = Image.fromarray(cv2.cvtColor(d.aligned_crop, cv2.COLOR_BGR2RGB)).resize((336, 336), Image.LANCZOS)
        save_rgb(crop, f"match_{k}.jpg")
    facts["cos_same"] = round(float(cosine_similarity(embs[0], embs[1])), 3)
    facts["cos_diff"] = round(float(cosine_similarity(embs[0], embs[2])), 3)
    facts["embedding_dim"] = int(np.asarray(embs[0]).shape[-1])
    facts["embedding_head"] = [round(float(v), 3) for v in np.asarray(embs[0]).ravel()[:4]]

    # ---- ViT input with its patch grid
    crop = d0.fake_crop.resize((224, 224), Image.BICUBIC).resize((448, 448), Image.NEAREST)
    draw = ImageDraw.Draw(crop)
    for t in range(0, 449, 32):
        draw.line([(t, 0), (t, 448)], fill=(255, 255, 255), width=2)
        draw.line([(0, t), (448, t)], fill=(255, 255, 255), width=2)
    save_rgb(crop, "vit_patches.png")

    # ---- what the detector looks at
    mid = pipe.detector.model_id
    proc = AutoImageProcessor.from_pretrained(mid)
    vit = AutoModelForImageClassification.from_pretrained(mid, attn_implementation="eager").eval()

    def score(path):
        d = pre.detect(cv2.imread(str(path)))
        p_vit, _label, p_swap = pipe.score_crops([d.fake_crop])[0]
        return d.fake_crop, float(pipe.combine(p_vit, p_swap))

    reals = []
    for path in sorted((FAKES / "real").glob("*.jpg"))[:N_REAL_CANDIDATES]:
        try:
            reals.append((score(path), path.name))
        except Exception:
            continue
    (real_crop, real_p), real_name = min(reals, key=lambda r: r[0][1])
    picks = [("heat_real.png", real_crop, real_p, real_name, "real")]
    for fname, out in ((SWAP_FAKE, "heat_swap.png"), (T2I_FAKE, "heat_t2i.png")):
        c, p = score(FAKES / "fake" / fname)
        picks.append((out, c, p, fname, "fake"))
    for out, c, p, src, truth in picks:
        px = proc(images=c, return_tensors="pt")["pixel_values"]
        save_rgb(overlay(c, rollout(vit, px)), out)
        facts[out] = {"source": src, "truth": truth, "p_fake": round(p, 3)}

    (OUT / "figures.json").write_text(json.dumps(facts, indent=2))
    print(json.dumps(facts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
