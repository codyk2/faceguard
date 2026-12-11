"""Train the face-swap "swap head": a logistic-regression head on frozen ViT features.

Why: the fine-tuned ViT (detector-dff-ft-lowres) misses inswapper face swaps of an enrolled
user (report/deepfake_attack.md). Full ViT fine-tuning is too slow on a 2-core CPU, so this
script trains a light head on features of the SAME ViT forward pass the app already runs
(hidden states of the fine-tuned ViT-B/16, backbone google/vit-base-patch16-224-in21k via
prithivMLmods/Deep-Fake-Detector-v2-Model). At inference the head costs ~0 ms extra.

Data (NO images of the evaluation identity, Cody, are used here):
  * reals = LFW originals + DeepFakeFace (IMDB-WIKI) reals
  * fakes = inswapper_128 swaps between DIFFERENT people of the same split: source person
    A's face (ArcFace embedding) swapped onto target person B's photo. Each target photo
    appears as BOTH a real and a swap (paired design), so photo style cannot separate the
    classes; only the swap can. A third of the LFW targets are first upscaled 2.2x with
    sensor-like noise ("lfw_up"), so the 128 px swap is pasted onto a larger, webcam-sized
    face, like on a 960x540 webcam frame.
  * splits are BY PERSON (LFW name / IMDB-WIKI id hash): 70% train / 15% val / 15% test.
  * each crop is also scored under 2 seeded degradations (downscale + JPEG; blur + noise +
    colour + JPEG), with the same parameters for the real and the swap of a pair.

Steps (from backend/):
    uv run python ../scripts/train_swap_detector.py swaps --splits train &   # ~40 min on 2 cores:
    uv run python ../scripts/train_swap_detector.py swaps --splits val test  #   pairs -> data/swap_detector/
    uv run python ../scripts/train_swap_detector.py features   # ~30 min: ViT features (npz)
    uv run python ../scripts/train_swap_detector.py train      # seconds: head + calibration
    uv run python ../scripts/train_swap_detector.py checks     # genuine check sets (eval only)
Artifact: data/models/swap-head/{swap_head.npz, meta.json} (not in git). Metrics and sha256
are written to report/swap_detector.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import _common as C
import cv2
import numpy as np
from PIL import Image, ImageFilter

from app.config import settings  # noqa: E402
from app.ml.interfaces import NoFaceError  # noqa: E402
from app.ml.swap_detector import FEATURE_SPEC, SWAP_HEAD_DIR, features_from_hidden  # noqa: E402

WORK = C.DATA_DIR / "swap_detector"
CROPS = WORK / "crops"
FEATS = WORK / "features.npz"
REPORT = C.ROOT / "report" / "swap_detector.json"
SEED = 2027
N_TARGETS = {"train": 600, "val": 200, "test": 200}   # LFW target photos per split
VARIANTS = 3                                          # v0 clean, v1 lowres+jpeg, v2 blur/noise/colour+jpeg
ENROLLED_LFW = None


def split_of(key: str) -> str:
    h = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 100
    return "train" if h < 70 else ("val" if h < 85 else "test")


def lfw_dir() -> Path:
    return C.LFW_DIR if C.LFW_DIR.is_dir() else C.DATA_DIR / "deepfake_attack" / "dl" / "lfw"


def fakes_dir() -> Path:
    return C.FAKES_DIR if C.FAKES_DIR.is_dir() else C.DATA_DIR / "deepfake_attack" / "dl" / "fakes"


def enrolled_names() -> set[str]:
    import sqlite3

    db = C.DATA_DIR / "faceguard.db"
    if not db.exists():
        return set()
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return {r[0].replace(" ", "_") for r in conn.execute("SELECT name FROM identities")}
    finally:
        conn.close()


def upscale_webcam(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """LFW 250 px -> ~550 px with mild sharpening and sensor noise (webcam-sized face)."""
    f = rng.uniform(2.0, 2.4)
    up = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(up, (0, 0), 1.2)
    up = cv2.addWeighted(up, 1.4, blur, -0.4, 0)
    noise = np.random.default_rng(rng.randint(0, 2**31)).normal(0, 2.5, up.shape)
    return np.clip(up.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def jpeg_roundtrip(img: np.ndarray, q: int = 90) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


# --------------------------------------------------------------------------- swaps
def cmd_swaps(args) -> None:
    from app.ml.preprocess import INSIGHTFACE_PROVIDERS, FacePreprocessor
    from deepfake_attack import insight_face, load_swapper

    pre = FacePreprocessor(settings)
    swapper, _sha = load_swapper(INSIGHTFACE_PROVIDERS)
    rng = random.Random(SEED)
    CROPS.mkdir(parents=True, exist_ok=True)
    enrolled = enrolled_names()

    C.LFW_DIR = lfw_dir()
    people = C.lfw_people()
    by_split: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for name in sorted(people):
        if name not in enrolled:
            by_split[split_of("lfw:" + name)].append(name)

    # DFF reals as extra (higher-resolution) targets; each IMDB-WIKI file is its own group
    dff = sorted((fakes_dir() / "real").glob("*.jpg"))
    dff_by_split: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    for p in dff:
        dff_by_split[split_of("dff:" + p.stem.split("_")[2])].append(p)

    rows = []
    t0 = time.time()
    # index written incrementally (flushed per pair), so an interrupted run keeps its pairs
    index_f = open(WORK / f"index_{'_'.join(args.splits)}.csv", "w", newline="")
    writer = None
    for split in args.splits:
        rng = random.Random(f"{SEED}-{split}")      # same pairs whichever splits run together
        names = by_split[split][:]
        rng.shuffle(names)
        n_t = int(N_TARGETS[split] * args.scale)
        targets = names[:n_t]
        sources = names[n_t:] or names                 # source people disjoint from targets
        src_faces = []
        for s in sources[: max(40, n_t // 5)]:          # pool of source identities
            img = cv2.imread(str(rng.choice(people[s])))
            try:
                src_faces.append((s, insight_face(pre, img, with_embedding=True)))
            except NoFaceError:
                continue
        jobs = [("lfw", n, rng.choice(people[n])) for n in targets]
        jobs += [("dff", p.stem.split("_")[2], p) for p in dff_by_split[split][: int(len(dff_by_split[split]) * args.scale) or None]]
        rng.shuffle(jobs)                               # mixed order: an early stop keeps both domains
        for k, (dom, group, path) in enumerate(jobs):
            img = cv2.imread(str(path))
            if img is None:
                continue
            domain = dom
            if dom == "lfw" and rng.random() < 1 / 3:
                img = upscale_webcam(img, rng)
                domain = "lfw_up"
            src_name, src = rng.choice(src_faces)
            try:
                tgt = insight_face(pre, img)
            except NoFaceError:
                continue
            fake = swapper.get(img, tgt, src, paste_back=True)
            pair = f"{split}_{k:05d}"
            ok = True
            out = []
            for label, im in (("real", img), ("swap", fake)):
                im = jpeg_roundtrip(im, 90)           # both classes: one q90 JPEG (like the attack)
                try:
                    face = pre.detect(im)
                except NoFaceError:
                    ok = False
                    break
                yaw, _pitch = pre.head_pose(im, face)
                rel = f"{pair}_{label}.png"
                out.append({"path": rel, "label": label, "split": split, "group": f"{dom}:{group}",
                            "domain": domain, "pair": pair, "source": src_name, "yaw": round(yaw, 1),
                            "face_px": int(face.face_box.x2 - face.face_box.x1), "crop": face.fake_crop})
            if not ok:
                continue
            for r in out:
                r.pop("crop").save(CROPS / r["path"])
                rows.append(r)
                if writer is None:
                    writer = csv.DictWriter(index_f, fieldnames=list(r))
                    writer.writeheader()
                writer.writerow(r)
            index_f.flush()
            if k % 50 == 0:
                print(f"  {split}: {k}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    index_f.close()
    print(f"wrote {len(rows)} crops ({len(rows) // 2} pairs) to {CROPS} in {time.time() - t0:.0f}s")


# --------------------------------------------------------------------------- features
def degrade(im: Image.Image, variant: int, seed: int) -> Image.Image:
    """Seeded degradation; the real and swap of a pair share `seed`, so they get identical ones."""
    if variant == 0:
        return im
    rng = random.Random(seed * 10 + variant)
    if variant == 1:  # low resolution + JPEG (small faces, LFW-like)
        target = rng.randint(64, 150)
        f = min(1.0, target / max(im.size))
        im = im.resize((max(16, int(im.width * f)), max(16, int(im.height * f))),
                       rng.choice([Image.BILINEAR, Image.BICUBIC]))
        q = rng.randint(50, 85)
    else:             # webcam-ish: blur, noise, brightness/contrast, JPEG, flip
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.3)))
        a = np.asarray(im, dtype=np.float32)
        a = a * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20)
        a += np.random.default_rng(seed).normal(0, rng.uniform(1, 5), a.shape)
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        if rng.random() < 0.5:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        q = rng.randint(65, 95)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def vit_features(det, images: list[Image.Image], batch: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """(features, P(fake) of the ViT) for a list of RGB crops, same code path as the app."""
    import torch

    feats, probs = [], []
    with torch.inference_mode():
        for i in range(0, len(images), batch):
            px = det.processor(images=images[i:i + batch], return_tensors="pt")["pixel_values"]
            out = det.model(pixel_values=px.to(det.device), output_hidden_states=True)
            p = torch.softmax(out.logits.float(), -1)[:, det.fake_index].cpu().numpy()
            feats.append(features_from_hidden(out.hidden_states, FEATURE_SPEC))
            probs.append(p)
    return np.concatenate(feats).astype(np.float32), np.concatenate(probs)


def read_index() -> list[dict]:
    rows = []
    for p in sorted(WORK.glob("index_*.csv")):
        with open(p) as f:
            rows += list(csv.DictReader(f))
    return rows


def cmd_features(args) -> None:
    from app.ml.detector import ViTFakeDetector

    det = ViTFakeDetector()
    rows = read_index()
    done = {}
    if FEATS.exists():   # incremental: keep features already computed (same crop + variant)
        d = np.load(FEATS)
        done = {(p, int(v)): i for i, (p, v) in enumerate(zip(d["path"], d["variant"]))}
        old = (d["X"], d["p_vit"])
    if args.splits:
        rows = [r for r in rows if r["split"] in args.splits]
    keep = sorted(done.items(), key=lambda kv: kv[1])   # every cached (path, variant)
    meta, ims = [], []
    for r in rows:
        if all((r["path"], v) in done for v in range(VARIANTS)):
            continue
        im = Image.open(CROPS / r["path"]).convert("RGB")
        seed = int(hashlib.sha256(r["pair"].encode()).hexdigest()[:8], 16)
        for v in range(VARIANTS):
            if (r["path"], v) not in done:
                ims.append(degrade(im, v, seed))
                meta.append((r["path"], v))
    t0 = time.time()
    X, P = [], []
    step = 256
    for i in range(0, len(ims), step):
        x, p = vit_features(det, ims[i:i + step])
        X.append(x)
        P.append(p)
        print(f"  features {i + len(x)}/{len(ims)} ({time.time() - t0:.0f}s)", flush=True)
    Xn = np.concatenate(X).astype(np.float16) if X else np.zeros((0, 768 * len(FEATURE_SPEC["blocks"])), np.float16)
    Pn = np.concatenate(P) if P else np.zeros(0)
    if keep:
        ki = np.array([i for _k, i in keep])
        Xn = np.concatenate([old[0][ki], Xn])
        Pn = np.concatenate([old[1][ki], Pn])
        meta = [k for k, _i in keep] + meta
    np.savez_compressed(FEATS, X=Xn, p_vit=Pn,
                        path=np.array([m[0] for m in meta]), variant=np.array([m[1] for m in meta]))
    print(f"wrote {FEATS} in {time.time() - t0:.0f}s")


# --------------------------------------------------------------------------- train
def _load():
    d = np.load(FEATS)
    idx = {r["path"]: r for r in read_index()}
    rows = [idx[p] for p in d["path"]]
    return d["X"].astype(np.float32), d["p_vit"], d["variant"], rows


def auc(p, y) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p)) if len(set(y)) == 2 else float("nan")


def threshold_at_fpr(p_real: np.ndarray, fpr: float) -> float:
    return float(np.quantile(p_real, 1 - fpr))


def metrics(p, y, t) -> dict:
    p, y = np.asarray(p), np.asarray(y)
    return {"n_real": int((y == 0).sum()), "n_swap": int((y == 1).sum()), "auc": round(auc(p, y), 4),
            "fpr": round(float((p[y == 0] >= t).mean()), 4), "tpr": round(float((p[y == 1] >= t).mean()), 4)}


def cmd_train(args) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X, p_vit, variant, rows = _load()
    y = np.array([r["label"] == "swap" for r in rows], dtype=int)
    split = np.array([r["split"] for r in rows])
    tr, va, te = split == "train", split == "val", split == "test"
    blocks = FEATURE_SPEC["blocks"]
    dim = X.shape[1] // len(blocks)
    print(f"{X.shape[0]} samples, {len(blocks)} blocks x {dim}; train {tr.sum()} val {va.sum()} test {te.sum()}")

    def cols(names):
        return np.concatenate([np.arange(blocks.index(b) * dim, (blocks.index(b) + 1) * dim) for b in names])

    # model selection on val (AUC on all variants, and TPR at 1% val FPR)
    candidates = {
        "cls12": ["cls12"],
        "cls12+mean12": ["cls12", "mean12"],
        "mid": ["mean6", "mean8", "cls8"],
        "all": blocks,
    }
    results = []
    for fname, names in candidates.items():
        c = cols(names)
        sc = StandardScaler().fit(X[tr][:, c])
        for Cr in (0.001, 0.01, 0.1):
            clf = LogisticRegression(C=Cr, max_iter=3000).fit(sc.transform(X[tr][:, c]), y[tr])
            pv = clf.predict_proba(sc.transform(X[va][:, c]))[:, 1]
            t1 = threshold_at_fpr(pv[y[va] == 0], 0.01)
            r = {"features": fname, "C": Cr, "val_auc": round(auc(pv, y[va]), 4),
                 "val_tpr_at_1pct": round(float((pv[y[va] == 1] >= t1).mean()), 4)}
            results.append(r)
            print("  ", r, flush=True)
    best = max(results, key=lambda r: (r["val_tpr_at_1pct"], r["val_auc"]))
    print("best:", best)
    names = candidates[best["features"]]
    c = cols(names)
    sc = StandardScaler().fit(X[tr][:, c])
    clf = LogisticRegression(C=best["C"], max_iter=3000).fit(sc.transform(X[tr][:, c]), y[tr])

    def score(mask):
        return clf.predict_proba(sc.transform(X[mask][:, c]))[:, 1]

    pv, pt = score(va), score(te)
    # per-frame threshold: <= args.fpr of val REAL crops (all variants) flagged
    t_swap = threshold_at_fpr(pv[y[va] == 0], args.fpr)
    out_dir = SWAP_HEAD_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "swap_head.npz", w=clf.coef_[0].astype(np.float64), b=np.float64(clf.intercept_[0]),
             mu=sc.mean_, sigma=sc.scale_)
    meta = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "backbone": settings.detector_model_id, "feature_spec": FEATURE_SPEC, "blocks_used": names,
            "C": best["C"], "t_swap": round(t_swap, 6), "calibrated_val_fpr": args.fpr}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    sha = C.sha256_file(out_dir / "swap_head.npz")

    def per(mask_all, p_all, extra=None):
        out = {}
        sub_rows = [r for r, m in zip(rows, mask_all) if m]
        v = variant[mask_all]
        yy = y[mask_all]
        pvit = p_vit[mask_all]
        for name, sel in (("all_variants", np.ones(len(yy), bool)), ("clean_v0", v == 0)):
            out[name] = {"swap_head": metrics(p_all[sel], yy[sel], t_swap),
                         "vit_at_t_fake": metrics(pvit[sel], yy[sel], settings.t_fake),
                         "combined_or": metrics(np.maximum(pvit[sel] >= settings.t_fake,
                                                           p_all[sel] >= t_swap).astype(float), yy[sel], 0.5)}
        for dom in ("lfw", "lfw_up", "dff"):
            sel = np.array([r["domain"] == dom for r in sub_rows])
            if sel.any():
                out[f"domain_{dom}"] = {"swap_head": metrics(p_all[sel], yy[sel], t_swap)}
        return out

    rep = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    rep.update({
        "created_at": meta["created_at"], "artifact": str(out_dir.relative_to(C.ROOT)),
        "artifact_sha256": sha, "head": "logistic regression (sklearn), standardized features",
        "backbone": meta["backbone"], "blocks_used": names, "C": best["C"], "t_swap": round(t_swap, 4),
        "calibrated_val_fpr": args.fpr, "model_selection": results,
        "n_crops": {s: int((split == s).sum() // VARIANTS) for s in ("train", "val", "test")},
        "n_groups": {s: len({r["group"] for r, m in zip(rows, split == s) if m}) for s in ("train", "val", "test")},
        "val": per(va, pv), "test": per(te, pt),
    })
    REPORT.write_text(json.dumps(rep, indent=1))
    print(json.dumps({"t_swap": t_swap, "sha": sha, "val": rep["val"]["clean_v0"], "test": rep["test"]}, indent=1))


# --------------------------------------------------------------------------- checks
def cmd_checks(args) -> None:
    """Score genuine (Cody, evaluation only) and attack frame sets with ViT + swap head."""
    from app.ml.pipeline import load_pipeline

    pipe = load_pipeline()
    head = pipe.swap_head
    if head is None:
        raise SystemExit("swap head not loaded")
    D = C.DATA_DIR
    sets = {
        "genuine_attempt_4": sorted((D / "attempts" / "4").glob("*.jpg")),
        "genuine_attempt_5": sorted((D / "attempts" / "5").glob("*.jpg")),
        "genuine_attempt_6": sorted((D / "attempts" / "6").glob("*.jpg")),
        "genuine_headturn_video": sorted((D / "deepfake_attack" / "video_frames_orig").glob("*.jpg")),
        "attack_swapped_headturn_video": sorted((D / "deepfake_attack" / "video_frames_swap").glob("*.jpg")),
        "attack_A_swaps_selfie": sorted((D / "deepfake_attack" / "swaps_lfw_selfie").glob("*.jpg")),
        "attack_A2_swaps_videosrc": sorted((D / "deepfake_attack" / "swaps_lfw_videosrc").glob("*.jpg")),
        "dff_fakes_all": sorted((fakes_dir() / "fake").glob("*.jpg")),
        "dff_reals_all": sorted((fakes_dir() / "real").glob("*.jpg")),
    }
    out = {}
    for name, paths in sets.items():
        pv, ps, yaws = [], [], []
        for p in paths:
            img = cv2.imread(str(p))
            try:
                face = pipe.preprocessor.detect(img)
            except NoFaceError:
                continue
            p_vit, _l, p_swap = pipe.score_crop(face.fake_crop)
            pv.append(p_vit)
            ps.append(p_swap)
            yaws.append(pipe.preprocessor.head_pose(img, face)[0])
        pv, ps = np.array(pv), np.array(ps)
        out[name] = {"n_faces": len(pv), "n_files": len(paths),
                     "vit_ge_t_fake": int((pv >= settings.t_fake).sum()),
                     "swap_raw_ge_t_swap": int((ps >= head.t_swap).sum()),
                     "swap_max": round(float(ps.max()), 4) if len(ps) else None,
                     "swap_mean": round(float(ps.mean()), 4) if len(ps) else None,
                     "per_frame": [{"yaw": round(float(a), 1), "p_vit": round(float(b), 4), "p_swap": round(float(c), 4)}
                                   for a, b, c in zip(yaws, pv, ps)]}
        print(name, {k: v for k, v in out[name].items() if k != "per_frame"}, flush=True)
    rep = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    rep["frame_checks"] = out
    REPORT.write_text(json.dumps(rep, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("swaps")
    s.add_argument("--scale", type=float, default=1.0, help="fraction of the default target counts")
    s.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                   help="run splits in separate processes to use both cores")
    s.set_defaults(func=cmd_swaps)
    fe = sub.add_parser("features")
    fe.add_argument("--splits", nargs="*", default=None, help="only these splits (others kept if cached)")
    fe.set_defaults(func=cmd_features)
    t = sub.add_parser("train")
    t.add_argument("--fpr", type=float, default=0.01, help="per-crop FPR on val reals for t_swap")
    t.set_defaults(func=cmd_train)
    sub.add_parser("checks").set_defaults(func=cmd_checks)
    args = ap.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
