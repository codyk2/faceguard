"""Before/after evaluation of the swap head on the deepfake attacks and genuine logins.

"before" = the app without the swap head (ViT on the 3 most frontal login frames);
"after"  = the app with it (P(fake) = max(ViT, calibrated swap head) on the 3 most frontal
           + settings.login_fake_turned_frames most turned frames; --turned sweeps others).
Both use the SAME pipeline object and decision code (pipe.swap_head toggled), the same
seeds, challenges and offsets as scripts/deepfake_attack.py (whose functions are reused).

  A   Cody's selfie face swapped onto 50 LFW photos (seed 1234)  -> pipe.verify
  A2  same with the first head-turn video frame as source        -> pipe.verify
  B   head-turn video, original and swapped, every 2-step challenge x offset + 40 random
      trials -> evaluate_login (window rebuilt like analyze_sequence; checked against a
      fresh analyze_sequence on window 0)
  C   DeepFakeFace insight swaps of strangers                    -> pipe.verify
  G   Cody's real webcam logins data/attempts/{4,5,6}: replayed through analyze_sequence +
      evaluate_login with the stored steps/timestamps and claimed identity; and latency.
Evaluation only: none of these images were used to train the head.

Usage (from backend/): uv run python ../scripts/eval_swap_detector.py
Writes report/swap_detector_eval.json (aggregates, no images).
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import subprocess
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import _common as C
import cv2
import numpy as np

from app.config import settings  # noqa: E402
from app.ml.interfaces import SequenceAnalysis, fake_frame_indices, make_template  # noqa: E402
from app.ml.liveness import CHALLENGE_PAIRS, frame_motion, random_steps  # noqa: E402
from app.ml.login import evaluate_login  # noqa: E402
from attack_sim import evaluate_frames, jpg  # noqa: E402
import deepfake_attack as DA  # noqa: E402
from train_swap_detector import split_of  # noqa: E402

OUT = C.ROOT / "report" / "swap_detector_eval.json"


def toggled(pipe, head):
    pipe.swap_head = head
    return pipe


def verify_both(pipe, head, template, img) -> dict:
    b = toggled(pipe, None).verify(jpg(img), template)
    a = toggled(pipe, head).verify(jpg(img), template)
    return {"before": b.decision.value, "after": a.decision.value, "sim": b.similarity,
            "p_before": b.fake_probability, "p_after": a.fake_probability}


def image_attack(pipe, head, template, swapper, src, enrolled, n, seed, tag):
    people = C.lfw_people()
    rng = random.Random(seed)
    pool = sorted(p for p in people if p.replace("_", " ") not in enrolled)
    rng.shuffle(pool)
    rows = []
    for name in pool:
        if len(rows) >= n:
            break
        path = rng.choice(people[name])
        img = DA.read(path)
        fake = DA.swap(pipe.preprocessor, swapper, src, img)
        if fake is None:
            continue
        r = verify_both(pipe, head, template, fake)
        r["target"] = path.name
        r["control"] = verify_both(pipe, head, template, img)
        rows.append(r)
    return rows


def count(rows, key):
    return dict(Counter(r[key] for r in rows))


def per_frame(pipe, head, frames: list[bytes]):
    """_analyze_frame on every frame + ViT and swap head on every face (one forward pass)."""
    per = [pipe._analyze_frame(i, b) for i, b in enumerate(frames)]
    toggled(pipe, head)
    out = []
    for fa, aligned, crop, _t in per:
        if fa.has_face:
            p_vit, _l, p_swap = pipe.score_crop(crop)
        else:
            p_vit = p_swap = None
        out.append((fa, aligned, p_vit, p_swap))
    return out


def window(pipe, head, per, start, length, n_turned, use_head):
    w = per[start:start + length]
    frames = [replace(fa, index=i, fake_probability=None) for i, (fa, *_r) in enumerate(w)]
    idx = fake_frame_indices(frames, settings.login_fake_frames, n_turned if use_head else 0)
    probs = []
    for i in idx:
        _fa, _a, p_vit, p_swap = w[i]
        p = toggled(pipe, head if use_head else None).combine(p_vit, p_swap if use_head else None)
        frames[i].fake_probability = p
        probs.append(p)
    return SequenceAnalysis(frames=frames, fake_probability=max(probs) if probs else None,
                            fake_frames=idx, frame_motion=frame_motion([a for _f, a, *_r in w]))


def video_attack(pipe, head, template, swapper, src, trials, seed, turned_list):
    orig_paths = DA.extract_frames(DA.WORK / "video_frames_orig", 640)
    orig, swp = [], []
    for p in orig_paths:
        img = DA.read(p)
        fake = DA.swap(pipe.preprocessor, swapper, src, img)
        orig.append(jpg(img))
        swp.append(jpg(fake if fake is not None else img))
    length = min(int(round((settings.challenge_hold_frontal_s + 2 * settings.challenge_step_seconds)
                           * 1000 / settings.challenge_capture_interval_ms)) + 1, settings.challenge_max_frames)
    n_off = len(orig) - length + 1
    res = {"frames": len(orig), "window_frames": length, "offsets": n_off, "configs": {}}
    pers = {lab: per_frame(pipe, head, fr) for lab, fr in (("original", orig), ("swapped", swp))}
    # consistency: cached window == fresh analyze_sequence (with head, default turned frames)
    chk = toggled(pipe, head).analyze_sequence(swp[:length], settings.login_fake_frames)
    ref = window(pipe, head, pers["swapped"], 0, length, settings.login_fake_turned_frames, True)
    res["cache_check"] = {"fresh": chk.fake_probability, "cached": ref.fake_probability,
                          "fresh_frames": chk.fake_frames, "cached_frames": ref.fake_frames}
    for lab, per in pers.items():
        res[lab + "_per_frame"] = [{"yaw": None if fa.yaw is None else round(fa.yaw, 1),
                                    "p_vit": None if pv is None else round(pv, 4),
                                    "p_swap": None if ps is None else round(ps, 4)} for fa, _a, pv, ps in per]
    configs = [("before", 0, False)] + [(f"after_turned{k}", k, True) for k in turned_list]
    for name, k, use in configs:
        res["configs"][name] = {}
        for lab, per in pers.items():
            ex = []
            for off in range(n_off):
                seq = window(pipe, head, per, off, length, k, use)
                for steps in CHALLENGE_PAIRS:
                    ex.append(evaluate_frames(pipe, template, steps, None, lab, seq=seq))
            rng = random.Random(seed)
            rd = []
            for _ in range(trials):
                steps = random_steps(rng)
                off = rng.randint(0, n_off - 1)
                seq = window(pipe, head, per, off, length, k, use)
                rd.append(evaluate_frames(pipe, template, steps, None, lab, seq=seq))
            res["configs"][name][lab] = {"exhaustive": count(ex, "decision"), "random": count(rd, "decision"),
                                         "n_exhaustive": len(ex), "n_random": len(rd),
                                         "max_p_fake": round(max(r["fake_probability"] for r in ex), 4)}
        print(name, json.dumps(res["configs"][name]), flush=True)
    return res


def genuine_logins(pipe, head, turned_list):
    conn = sqlite3.connect(f"file:{C.DATA_DIR / 'faceguard.db'}?mode=ro", uri=True)
    out = {}
    for aid in (4, 5, 6):
        d = C.DATA_DIR / "attempts" / str(aid)
        row = conn.execute("SELECT identity_id, decision, fake_probability, steps_json, timestamps_json "
                           "FROM attempts WHERE id = ?", (aid,)).fetchone()
        if row is None or not d.is_dir():
            continue
        ident, logged, logged_p, steps, ts = row
        embs = [np.frombuffer(r[0], dtype=np.float32).copy() for r in
                conn.execute("SELECT vector FROM embeddings WHERE identity_id = ?", (ident,))]
        template = make_template(embs)
        frames = [p.read_bytes() for p in sorted(d.glob("frame*.jpg"))]
        steps, ts = json.loads(steps), json.loads(ts) if ts else None
        r = {"identity_id": ident, "logged_decision": logged, "logged_p_fake": logged_p, "frames": len(frames)}
        for name, k, use in [("before", 0, False)] + [(f"after_turned{k}", k, True) for k in turned_list]:
            cfg = settings.model_copy(update={"login_fake_turned_frames": k})
            pipe.cfg = cfg
            toggled(pipe, head if use else None)
            pipe.analyze_sequence(frames[:3], settings.login_fake_frames)   # warm
            t0 = time.perf_counter()
            seq = pipe.analyze_sequence(frames, settings.login_fake_frames)
            ms = (time.perf_counter() - t0) * 1000
            ev = evaluate_login(seq, template, steps, ts, cfg)
            r[name] = {"decision": ev.decision.value, "p_fake": round(ev.fake_probability, 4),
                       "fake_frames": seq.fake_frames, "latency_ms": round(ms), "vit_ms": seq.timings_ms.get("fake")}
        pipe.cfg = settings
        out[f"attempt_{aid}"] = r
        print(aid, json.dumps(r), flush=True)
    conn.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-targets", type=int, default=50)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--turned", type=int, nargs="+", default=[0, 3, 6, 25])
    ap.add_argument("--skip", nargs="*", default=[])
    args = ap.parse_args()
    for attr, sub in (("LFW_DIR", "lfw"), ("FAKES_DIR", "fakes")):
        if not getattr(C, attr).is_dir():
            setattr(C, attr, DA.WORK / "dl" / sub)

    from app.ml.pipeline import load_pipeline
    from app.ml.preprocess import INSIGHTFACE_PROVIDERS

    pipe = load_pipeline()
    head = pipe.swap_head
    if head is None:
        raise SystemExit("swap head missing: run `make train-swap-detector` first")
    name, template, _n, enrolled = DA.load_template(C.DATA_DIR / "faceguard.db", DA.IDENTITY_ID)
    swapper, _sha = DA.load_swapper(INSIGHTFACE_PROVIDERS)
    src = DA.insight_face(pipe.preprocessor, DA.read(DA.SELFIE), with_embedding=True)
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    out.update({"seed": args.seed, "t_fake": settings.t_fake, "t_swap": head.t_swap,
                "login_fake_frames": settings.login_fake_frames,
                "login_fake_turned_frames_default": settings.login_fake_turned_frames,
                "challenge_steps": settings.challenge_steps})
    t0 = time.time()
    if "G" not in args.skip:
        out["genuine_logins"] = genuine_logins(pipe, head, args.turned)
    if "A" not in args.skip:
        rows = image_attack(pipe, head, template, swapper, src, enrolled, args.n_targets, args.seed, "selfie")
        out["attack_a"] = {"before": count(rows, "before"), "after": count(rows, "after"),
                           "control_before": count([r["control"] for r in rows], "before"),
                           "control_after": count([r["control"] for r in rows], "after"), "rows": rows}
        print("A", {k: v for k, v in out["attack_a"].items() if k != "rows"}, flush=True)
        vpath = DA.WORK / "source_video_frame.jpg"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(DA.VIDEO), "-vf", "scale=-2:640",
                        "-frames:v", "1", "-q:v", "2", str(vpath)], check=True)
        vsrc = DA.insight_face(pipe.preprocessor, DA.read(vpath), with_embedding=True)
        rows = image_attack(pipe, head, template, swapper, vsrc, enrolled, args.n_targets, args.seed, "videosrc")
        out["attack_a2"] = {"before": count(rows, "before"), "after": count(rows, "after"), "rows": rows}
        print("A2", {k: v for k, v in out["attack_a2"].items() if k != "rows"}, flush=True)
    if "C" not in args.skip:
        import csv

        fdir = C.FAKES_DIR
        with open(fdir / "manifest.csv") as f:
            man = list(csv.DictReader(f))
        rows_c, rows_r = [], []
        for m in man:
            img = DA.read(fdir / m["file"])
            r = verify_both(pipe, head, template, img)
            r["kind"] = m["source_zip"]
            r["head_split"] = split_of("dff:" + Path(m["file"]).stem.split("_")[2]) if m["label"] == "real" else None
            (rows_r if m["label"] == "real" else rows_c).append(r)
        out["attack_c"] = {k: {"before": count([r for r in rows_c if r["kind"] == k], "before"),
                               "after": count([r for r in rows_c if r["kind"] == k], "after")}
                           for k in sorted({r["kind"] for r in rows_c})}
        # DFF reals vs Cody: fake flag rate (any REJECT_FAKE is a false positive)
        # (only the swap head's TEST-split reals are unseen; train/val ones were used to fit/calibrate)
        test_r = [r for r in rows_r if r["head_split"] == "test"]
        out["dff_reals_vs_cody"] = {"all_before": count(rows_r, "before"), "all_after": count(rows_r, "after"),
                                    "test_split_before": count(test_r, "before"),
                                    "test_split_after": count(test_r, "after")}
        print("C", out["attack_c"], out["dff_reals_vs_cody"], flush=True)
    if "B" not in args.skip:
        out["attack_b"] = video_attack(pipe, head, template, swapper, src, args.trials, args.seed, args.turned)
    out["seconds"] = round(time.time() - t0)
    OUT.write_text(json.dumps(out, indent=1, default=float))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
