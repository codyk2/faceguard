"""Deepfake attacks against an ENROLLED person (identity 11, Cody Kandarian, who consented).

Everything runs offline against the real models and the SAME decision code as the API:
  /verify  -> app.ml.pipeline.FaceGuardPipeline.verify (decide(): REJECT_FAKE first)
  /login   -> app.ml.login.evaluate_login, frames analysed like analyze_sequence
The template is identity 11's stored embeddings from data/faceguard.db (opened read-only),
combined with interfaces.make_template exactly like store.get_template.

Face swapping uses InsightFace's inswapper_128.onnx (data/models/inswapper_128.onnx). The
source identity is Cody's selfie (data/user_photos/cody_selfie.jpg); its ArcFace embedding
(buffalo_l w600k_r50, the same recogniser FaceGuard verifies with) drives the swap.

Attacks
  A  image face swap: Cody's face swapped onto N LFW photos of other people (one photo per
     person, random people, seed), each sent through /verify's pipeline. The un-swapped
     target photos are verified against Cody too, as a control.
  B  video deepfake + liveness: cody_headturns.mov sampled every 300 ms, Cody's selfie face
     swapped onto every frame (identity kept, swap artefacts added), and the frame sequence
     evaluated with evaluate_login as an injected stream: (1) exhaustively, every challenge x
     every start offset of a 26-frame login window (same protocol as
     data/user_photos/l2_video_replay.json), (2) --trials random (challenge, offset) trials
     with random.Random(seed). The ORIGINAL frames get the identical evaluation (control).
  C  DeepFakeFace 'insight' face-swap fakes (strangers) verified against Cody's template.

Generated faces stay under data/deepfake_attack/ (gitignored). Only aggregate numbers and
a P(fake) histogram (no faces) are written to report/.

Usage (from backend/):
    uv run python ../scripts/deepfake_attack.py                    # A (50 targets) + B + C
    uv run python ../scripts/deepfake_attack.py --n-targets 60 --trials 40 --skip-c
Outputs: report/deepfake_attack.json, report/deepfake_attack.md,
         report/figures/deepfake_pfake_hist.png
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import _common as C
import cv2
import numpy as np

from app.config import settings  # noqa: E402
from app.ml.interfaces import NoFaceError, SequenceAnalysis, make_template, most_frontal  # noqa: E402
from app.ml.liveness import CHALLENGE_PAIRS, frame_motion, random_steps  # noqa: E402
from app.ml.verifier import cosine_similarity  # noqa: E402
from app.schemas import Decision  # noqa: E402
from attack_sim import evaluate_frames, jpg  # noqa: E402  (same helper the L2-replay scenario uses)

REPORT_DIR = C.ROOT / "report"
FIG_DIR = REPORT_DIR / "figures"
WORK = C.DATA_DIR / "deepfake_attack"
SWAPPER_PATH = C.DATA_DIR / "models" / "inswapper_128.onnx"
SWAPPER_URL = "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx"
SWAPPER_SHA256 = "e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af"  # = HF LFS x-linked-etag
SELFIE = C.DATA_DIR / "user_photos" / "cody_selfie.jpg"
VIDEO = C.DATA_DIR / "user_photos" / "cody_headturns.mov"
REF_REPLAY = C.DATA_DIR / "user_photos" / "l2_video_replay.json"
IDENTITY_ID = 11
DECISIONS = [d.value for d in Decision]
T_FAKE_ALT = 0.87


# ---------------------------------------------------------------- setup helpers
def load_template(db: Path, identity_id: int) -> tuple[str, np.ndarray, int, list[str]]:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        name = conn.execute("SELECT name FROM identities WHERE id = ?", (identity_id,)).fetchone()
        rows = conn.execute("SELECT vector FROM embeddings WHERE identity_id = ? ORDER BY id",
                            (identity_id,)).fetchall()
        enrolled = [r[0] for r in conn.execute("SELECT name FROM identities").fetchall()]
    finally:
        conn.close()
    if not name or not rows:
        raise SystemExit(f"identity {identity_id} not found in {db}")
    embs = [np.frombuffer(r[0], dtype=np.float32).copy() for r in rows]
    return name[0], make_template(embs), len(embs), enrolled


def load_swapper(providers):
    import insightface

    if not SWAPPER_PATH.exists():
        raise SystemExit(f"missing {SWAPPER_PATH}; download it from {SWAPPER_URL}")
    sha = C.sha256_file(SWAPPER_PATH)
    if sha != SWAPPER_SHA256:
        print(f"WARNING inswapper sha256 {sha} != {SWAPPER_SHA256}", flush=True)
    return insightface.model_zoo.get_model(str(SWAPPER_PATH), providers=providers), sha


def insight_face(pre, img: np.ndarray, with_embedding: bool = False):
    """Main face (FaceGuard's own selection rule) as an insightface Face object."""
    from insightface.app.common import Face

    d = pre.detect(img)  # NoFaceError propagates
    b = d.face_box
    f = Face(bbox=np.array([b.x1, b.y1, b.x2, b.y2], dtype=np.float32), kps=d.kps, det_score=b.score)
    if with_embedding:
        pre.rec_model.get(img, f)
    return f


def swap(pre, swapper, src_face, img: np.ndarray) -> np.ndarray | None:
    try:
        tgt = insight_face(pre, img)
    except NoFaceError:
        return None
    return swapper.get(img, tgt, src_face, paste_back=True)


def read(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise RuntimeError(f"cannot read {path}")
    return img


def verify_row(pipe, template, img: np.ndarray, extra: dict) -> dict:
    r = pipe.verify(jpg(img), template)
    out = {
        "decision": r.decision.value,
        "similarity": None if r.similarity is None else round(float(r.similarity), 4),
        "fake_probability": None if r.fake_probability is None else round(float(r.fake_probability), 4),
    }
    out.update(extra)
    return out


def stats(v: list[float]) -> dict | None:
    v = [x for x in v if x is not None]
    if not v:
        return None
    a = np.asarray(v, dtype=float)
    return {"n": len(v), "mean": round(float(a.mean()), 3), "median": round(float(np.median(a)), 3),
            "min": round(float(a.min()), 3), "p10": round(float(np.percentile(a, 10)), 3),
            "p90": round(float(np.percentile(a, 90)), 3), "max": round(float(a.max()), 3)}


def image_summary(rows: list[dict]) -> dict:
    dec = Counter(r["decision"] for r in rows)
    faced = [r for r in rows if r["similarity"] is not None]
    match = [r for r in faced if r["similarity"] >= settings.t_sim]
    caught = [r for r in match if r["fake_probability"] >= settings.t_fake]
    caught_alt = [r for r in match if r["fake_probability"] >= T_FAKE_ALT]
    return {
        "n": len(rows),
        "decisions": {d: dec.get(d, 0) for d in DECISIONS if d != "REJECT_LIVENESS"},
        "face_found": len(faced),
        "match_cody": len(match),
        "match_and_caught_t_fake": len(caught),
        "match_and_caught_t_fake_0.87": len(caught_alt),
        "accepted": dec.get("ACCEPT", 0),
        "accepted_if_t_fake_0.87": sum(1 for r in match if r["fake_probability"] < T_FAKE_ALT),
        "similarity": stats([r["similarity"] for r in faced]),
        "fake_probability": stats([r["fake_probability"] for r in faced]),
    }


# ---------------------------------------------------------------- attack A
def attack_a(pipe, template, swapper, src, enrolled, n_targets, seed, tag="selfie"):
    people = C.lfw_people()
    if not people:
        print("  A: no LFW tree at", C.LFW_DIR, "- skipped", flush=True)
        return None
    rng = random.Random(seed)
    pool = sorted(p for p in people if p.replace("_", " ") not in enrolled)
    rng.shuffle(pool)
    out_dir = WORK / f"swaps_lfw_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    swapped, control, skipped = [], [], []
    for name in pool:
        if len(swapped) >= n_targets:
            break
        path = rng.choice(people[name])
        img = read(path)
        fake = swap(pipe.preprocessor, swapper, src, img)
        if fake is None:
            skipped.append(path.name)
            continue
        cv2.imwrite(str(out_dir / f"swap_{path.stem}.jpg"), fake, [cv2.IMWRITE_JPEG_QUALITY, 95])
        swapped.append(verify_row(pipe, template, fake, {"target": path.name}))
        control.append(verify_row(pipe, template, img, {"target": path.name}))
        if len(swapped) % 10 == 0:
            print(f"  A: {len(swapped)}/{n_targets}", flush=True)
    return {"targets_without_face": skipped, "swapped": swapped, "control_unswapped": control,
            "summary": image_summary(swapped), "control_summary": image_summary(control)}


# ---------------------------------------------------------------- attack B
def extract_frames(dest: Path, height: int) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    for p in dest.glob("*.jpg"):
        p.unlink()
    ms = settings.challenge_capture_interval_ms
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(VIDEO), "-vf",
           f"fps=1000/{ms},scale=-2:{height}", "-q:v", "2", str(dest / "%03d.jpg")]
    subprocess.run(cmd, check=True)
    return sorted(dest.glob("*.jpg"))


def analyse_frames(pipe, frames: list[bytes]) -> list[tuple]:
    """Per-frame analysis exactly as analyze_sequence does it, plus ViT on EVERY face so a
    login window can take the max over its own 3 most frontal frames without re-running."""
    per = [pipe._analyze_frame(i, b) for i, b in enumerate(frames)]
    out = []
    for fa, aligned, fake_crop, _t in per:
        p = float(pipe.detector.predict(fake_crop)[0]) if fa.has_face else None
        out.append((fa, aligned, p))
    return out


def window_seq(per: list[tuple], start: int, length: int, n_fake: int) -> SequenceAnalysis:
    w = per[start:start + length]
    frames = [replace(fa, index=i, fake_probability=None) for i, (fa, _a, _p) in enumerate(w)]
    idx = most_frontal(frames, n_fake)
    probs = []
    for i in idx:
        frames[i].fake_probability = w[i][2]
        probs.append(w[i][2])
    return SequenceAnalysis(frames=frames, fake_probability=max(probs) if probs else None,
                            fake_frames=idx, frame_motion=frame_motion([a for _f, a, _p in w]))


def seq_summary(rows: list[dict]) -> dict:
    n = len(rows)
    dec = Counter(r["decision"] for r in rows)
    live = sum(r["liveness_passed"] for r in rows)
    pf = [r["fake_probability"] for r in rows]
    return {
        "trials": n,
        "decisions": {d: dec.get(d, 0) for d in DECISIONS},
        "liveness_pass": live,
        "would_accept_without_detector": sum(
            1 for r in rows if r["decision"] in ("ACCEPT", "REJECT_FAKE") and r["liveness_passed"]
            and r["similarity_min"] is not None and r["similarity_min"] >= settings.t_sim),
        "reject_fake_if_t_fake_0.87": sum(1 for r in rows if r["fake_probability"] is not None
                                          and r["fake_probability"] >= T_FAKE_ALT),
        "fake_probability": stats(pf),
        "similarity_min": stats([r["similarity_min"] for r in rows]),
    }


def slim(r: dict) -> dict:
    keys = ("scenario", "steps", "decision", "liveness_passed", "liveness_reason", "similarity",
            "similarity_min", "fake_probability", "frame_motion", "frames_with_face", "frames",
            "offset_frames")
    return {k: (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k)) for k in keys}


def attack_b(pipe, template, swapper, src, trials, seed, height):
    if not VIDEO.exists():
        print("  B: no video - skipped", flush=True)
        return None
    orig_paths = extract_frames(WORK / "video_frames_orig", height)
    swap_dir = WORK / "video_frames_swap"
    swap_dir.mkdir(parents=True, exist_ok=True)
    for p in swap_dir.glob("*.jpg"):
        p.unlink()
    orig, swp, swap_failed = [], [], []
    for i, p in enumerate(orig_paths):
        img = read(p)
        fake = swap(pipe.preprocessor, swapper, src, img)
        if fake is None:          # no face to swap onto: the injected stream shows the frame as is
            swap_failed.append(i)
            fake = img
        cv2.imwrite(str(swap_dir / p.name), fake, [cv2.IMWRITE_JPEG_QUALITY, 95])
        orig.append(jpg(img))
        swp.append(jpg(fake))
    print(f"  B: {len(orig)} frames ({height}px high), swap skipped (no face) on {len(swap_failed)}", flush=True)

    hold, step, ms = (settings.challenge_hold_frontal_s, settings.challenge_step_seconds,
                      settings.challenge_capture_interval_ms)
    length = min(int(round((hold + 2 * step) * 1000 / ms)) + 1, settings.challenge_max_frames)
    n_off = len(orig) - length + 1
    rng_seed = seed
    res = {"frames": len(orig), "window_frames": length, "offsets": n_off,
           "swap_skipped_frames": swap_failed}

    per_versions = {}
    for label, frames in (("original", orig), ("swapped", swp)):
        t0 = time.time()
        per = analyse_frames(pipe, frames)
        per_versions[label] = per
        print(f"  B: analysed {label} frames in {time.time() - t0:.0f}s", flush=True)
        # sanity check: the cached window equals a fresh analyze_sequence on that window
        if label == "swapped":
            chk = pipe.analyze_sequence(frames[:length], settings.login_fake_frames)
            ref = window_seq(per, 0, length, settings.login_fake_frames)
            res["cache_check"] = {"fresh_p_fake": chk.fake_probability, "cached_p_fake": ref.fake_probability,
                                  "fresh_motion": chk.frame_motion, "cached_motion": ref.frame_motion}

        exhaustive = []
        for off in range(n_off):
            seq = window_seq(per, off, length, settings.login_fake_frames)
            for steps in CHALLENGE_PAIRS:
                r = evaluate_frames(pipe, template, steps, None, f"B-{label}", {"offset_frames": off}, seq=seq)
                exhaustive.append(slim(r))
        rng = random.Random(rng_seed)          # identical challenges/offsets for both versions
        rand = []
        for _ in range(trials):
            steps = random_steps(rng)
            off = rng.randint(0, n_off - 1)
            seq = window_seq(per, off, length, settings.login_fake_frames)
            r = evaluate_frames(pipe, template, steps, None, f"B-{label}", {"offset_frames": off}, seq=seq)
            rand.append(slim(r))
        by_ch = {}
        for steps in CHALLENGE_PAIRS:
            key = "->".join(steps)
            rs = [r for r in exhaustive if "->".join(r["steps"]) == key]
            by_ch[key] = {"live": sum(r["liveness_passed"] for r in rs), "accept": sum(r["decision"] == "ACCEPT" for r in rs),
                          "reject_fake": sum(r["decision"] == "REJECT_FAKE" for r in rs), "n": len(rs)}
        pf_frames = [p for _fa, _a, p in per if p is not None]
        res[label] = {
            "per_frame": [{"i": fa.index, "face": fa.has_face,
                           "yaw": None if fa.yaw is None else round(fa.yaw, 1),
                           "pitch": None if fa.pitch is None else round(fa.pitch, 1),
                           "sim": None if fa.embedding is None else round(float(cosine_similarity(fa.embedding, template)), 4),
                           "p_fake": None if p is None else round(p, 4)} for fa, _a, p in per],
            "per_frame_p_fake": stats(pf_frames),
            "frames_p_fake_ge_t_fake": sum(p >= settings.t_fake for p in pf_frames),
            "exhaustive_summary": seq_summary(exhaustive),
            "exhaustive_by_challenge": by_ch,
            "random_summary": seq_summary(rand),
            "random_trials": rand,
            "exhaustive_trials": exhaustive,
        }
    # cases where the challenge matches the recording (original frames pass liveness):
    o_ex, s_ex = res["original"]["exhaustive_trials"], res["swapped"]["exhaustive_trials"]
    matched = [(a, b) for a, b in zip(o_ex, s_ex) if a["liveness_passed"]]
    res["matching_challenge_cases"] = {
        "n": len(matched),
        "original_decisions": dict(Counter(a["decision"] for a, _b in matched)),
        "swapped_decisions": dict(Counter(b["decision"] for _a, b in matched)),
        "swapped_live": sum(b["liveness_passed"] for _a, b in matched),
        "cases": [{"steps": "->".join(a["steps"]), "offset_ms": a["offset_frames"] * ms,
                   "orig": a["decision"], "swap": b["decision"], "swap_p_fake": b["fake_probability"],
                   "swap_sim_min": b["similarity_min"]} for a, b in matched],
    }
    # validation of the frame extraction against the reference replay's yaw trace
    if REF_REPLAY.exists():
        ref = json.loads(REF_REPLAY.read_text())
        ry = ref.get("yaw", [])
        my = [f["yaw"] for f in res["original"]["per_frame"]]
        pairs = [(a, b) for a, b in zip(my, ry) if a is not None and b is not None]
        if len(pairs) > 3:
            a, b = np.array(pairs).T
            res["yaw_vs_reference"] = {"n": len(pairs), "corr": round(float(np.corrcoef(a, b)[0, 1]), 4),
                                       "mean_abs_diff_deg": round(float(np.mean(np.abs(a - b))), 2),
                                       "reference_frames": ref.get("frames")}
    return res


# ---------------------------------------------------------------- attack C
def attack_c(pipe, template):
    fake_dir = C.FAKES_DIR / "fake"
    man = C.FAKES_DIR / "manifest.csv"
    if not fake_dir.is_dir():
        print("  C: no DeepFakeFace sample at", C.FAKES_DIR, "- skipped", flush=True)
        return None
    files = sorted(fake_dir.glob("*.jpg"))
    if man.exists():
        import csv

        with open(man) as f:
            rows = list(csv.DictReader(f))
        ins = {Path(r.get("file") or r.get("path") or "").name for r in rows
               if "insight" in " ".join(str(v) for v in r.values()).lower()}
        sel = [p for p in files if p.name in ins]
    else:
        sel = [p for p in files if "insight" in p.name.lower()]
    if not sel:
        print("  C: no 'insight' fakes found - skipped", flush=True)
        return None
    rows = [verify_row(pipe, template, read(p), {"file": p.name}) for p in sel]
    return {"summary": image_summary(rows), "rows": rows}


# ---------------------------------------------------------------- figure
def figure(out: dict, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    series = []
    a = out.get("attack_a")
    a2 = out.get("attack_a_video_source")
    if a:
        series.append(("A: LFW photos (un-swapped)", [r["fake_probability"] for r in a["control_unswapped"] if r["fake_probability"] is not None], "#9aa5b1"))
        series.append(("A: Cody (selfie source) swapped onto LFW", [r["fake_probability"] for r in a["swapped"] if r["fake_probability"] is not None], "#d1495b"))
    if a2:
        series.append(("A2: Cody (video-frame source) swapped onto LFW", [r["fake_probability"] for r in a2["swapped"] if r["fake_probability"] is not None], "#8f2d56"))
    b = out.get("attack_b")
    if b:
        series.append(("B: video frames, original", [f["p_fake"] for f in b["original"]["per_frame"] if f["p_fake"] is not None], "#2e86ab"))
        series.append(("B: video frames, swapped", [f["p_fake"] for f in b["swapped"]["per_frame"] if f["p_fake"] is not None], "#f18f01"))
    if not series:
        return False
    fig, axes = plt.subplots(len(series), 1, figsize=(7, 1.7 * len(series) + 0.6), sharex=True)
    axes = np.atleast_1d(axes)
    bins = np.linspace(0, 1, 41)
    for ax, (lab, v, col) in zip(axes, series):
        ax.hist(v, bins=bins, color=col)
        ax.axvline(settings.t_fake, color="#222", lw=1)
        ax.axvline(T_FAKE_ALT, color="#222", lw=1, ls="--")
        ax.set_ylabel("count")
        ax.set_title(f"{lab} (n={len(v)})", fontsize=9, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel(f"P(fake) from the fine-tuned ViT  (solid: T_FAKE {settings.t_fake}, dashed: {T_FAKE_ALT})")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


# ---------------------------------------------------------------- report
def render_md(o: dict) -> str:
    th = o["thresholds"]
    L = ["# Deepfake attacks against an enrolled person", "",
         f"Generated {o['created_at']} by `scripts/deepfake_attack.py` (seed {o['seed']}). "
         f"Target identity {o['identity_id']} ({o['identity_name']}, {o['template_embeddings']} enrolment "
         f"embedding(s), consented). T_SIM {th['t_sim']}, T_FAKE {th['t_fake']}. "
         f"Swap model inswapper_128.onnx, sha256 {o['swapper_sha256'][:16]}...", ""]
    sb = o.get("selfie_baseline")
    if sb:
        L += [f"Genuine baseline: Cody's own selfie through /verify -> {sb['decision']}, sim {sb['similarity']}, "
              f"P(fake) {sb['fake_probability']}.", ""]
    vb = o.get("video_source_baseline")
    if vb:
        L += [f"Genuine baseline: first frame of the head-turn video through /verify -> {vb['decision']}, "
              f"sim {vb['similarity']}, P(fake) {vb['fake_probability']}.", ""]
    for key, title in (("attack_a", "A. Cody's face (source: enrolment selfie) swapped onto LFW photos (/verify)"),
                       ("attack_a_video_source", "A2. Cody's face (source: first frame of the head-turn video, NOT the enrolment photo) swapped onto the same LFW photos (/verify)"),
                       ("attack_c", "C. DeepFakeFace 'insight' swaps of strangers vs Cody (/verify)")):
        a = o.get(key)
        if not a:
            continue
        L += [f"## {title}", "", "| set | n | ACCEPT | REJECT_FAKE | REJECT_MISMATCH | NO_FACE | sim >= T_SIM | of those P(fake) >= 0.90 | >= 0.87 | mean sim | mean P(fake) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        sets = [("swapped", a["summary"])] + ([("control (un-swapped)", a["control_summary"])] if "control_summary" in a else [])
        for lab, s in sets:
            d = s["decisions"]
            L.append(f"| {lab} | {s['n']} | {d['ACCEPT']} | {d['REJECT_FAKE']} | {d['REJECT_MISMATCH']} | {d['NO_FACE']} | "
                     f"{s['match_cody']} | {s['match_and_caught_t_fake']} | {s['match_and_caught_t_fake_0.87']} | "
                     f"{(s['similarity'] or {}).get('mean')} | {(s['fake_probability'] or {}).get('mean')} |")
        L.append("")
    b = o.get("attack_b")
    if b:
        L += ["## B. Video deepfake + liveness (injected stream)", "",
              f"{b['frames']} frames at {th['interval_ms']} ms; login window {b['window_frames']} frames; "
              f"{b['offsets']} start offsets x 10 challenges = {b['offsets'] * 10} exhaustive evaluations, plus "
              f"{o['trials']} random trials (seed {o['seed']}, same challenges/offsets for both versions).", "",
              "| frames | eval | n | ACCEPT | REJECT_LIVENESS | REJECT_FAKE | REJECT_MISMATCH | NO_FACE | live | mean P(fake) | mean sim_min |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for lab in ("original", "swapped"):
            for ev in ("exhaustive_summary", "random_summary"):
                s = b[lab][ev]
                d = s["decisions"]
                L.append(f"| {lab} | {ev.split('_')[0]} | {s['trials']} | {d['ACCEPT']} | {d['REJECT_LIVENESS']} | {d['REJECT_FAKE']} | "
                         f"{d['REJECT_MISMATCH']} | {d['NO_FACE']} | {s['liveness_pass']} | {(s['fake_probability'] or {}).get('mean')} | "
                         f"{(s['similarity_min'] or {}).get('mean')} |")
        m = b["matching_challenge_cases"]
        L += ["", f"Challenge/offset cases the ORIGINAL recording passes liveness on: {m['n']}. "
              f"Original decisions {m['original_decisions']}; swapped decisions {m['swapped_decisions']} "
              f"(swapped live {m['swapped_live']}).", ""]
        for lab in ("original", "swapped"):
            pf = b[lab]["per_frame_p_fake"] or {}
            L.append(f"- per-frame P(fake), {lab}: mean {pf.get('mean')}, median {pf.get('median')}, max {pf.get('max')}; "
                     f"frames >= T_FAKE: {b[lab]['frames_p_fake_ge_t_fake']}/{pf.get('n')}")
        L.append("")
    return "\n".join(L)


MARKER = "<!-- hand-written analysis below; kept when the script re-renders the tables -->"


def write_md(tables: str) -> None:
    path = REPORT_DIR / "deepfake_attack.md"
    tail = ""
    if path.exists() and MARKER in path.read_text():
        tail = path.read_text().split(MARKER, 1)[1]
    path.write_text(tables + "\n" + MARKER + tail)


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-targets", type=int, default=50, help="LFW people to swap Cody onto (attack A)")
    ap.add_argument("--trials", type=int, default=40, help="random login trials (attack B)")
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--video-height", type=int, default=640, help="frame height after downscaling")
    ap.add_argument("--skip-a", action="store_true")
    ap.add_argument("--skip-a2", action="store_true", help="skip A with the video-frame source")
    ap.add_argument("--skip-b", action="store_true")
    ap.add_argument("--skip-c", action="store_true")
    ap.add_argument("--lfw-dir", type=Path, default=None,
                    help="LFW tree (default data/lfw, else data/deepfake_attack/dl/lfw)")
    ap.add_argument("--fakes-dir", type=Path, default=None,
                    help="DeepFakeFace sample (default data/fakes, else data/deepfake_attack/dl/fakes)")
    ap.add_argument("--md-only", action="store_true", help="re-render report/deepfake_attack.md and the figure from the json")
    args = ap.parse_args()

    if args.md_only:
        o = json.loads((REPORT_DIR / "deepfake_attack.json").read_text())
        write_md(render_md(o))
        figure(o, FIG_DIR / "deepfake_pfake_hist.png")
        return 0

    # scripts/download_data.py layouts; FACEGUARD_DATA_DIR=data/deepfake_attack/dl gives the fallback
    for attr, arg, sub in (("LFW_DIR", args.lfw_dir, "lfw"), ("FAKES_DIR", args.fakes_dir, "fakes")):
        if arg is not None:
            setattr(C, attr, arg)
        elif not getattr(C, attr).is_dir() and (WORK / "dl" / sub).is_dir():
            setattr(C, attr, WORK / "dl" / sub)

    from app.ml.pipeline import load_pipeline
    from app.ml.preprocess import INSIGHTFACE_PROVIDERS

    t_start = time.time()
    print("loading pipeline ...", flush=True)
    pipe = load_pipeline()
    name, template, n_emb, enrolled = load_template(C.DATA_DIR / "faceguard.db", IDENTITY_ID)
    swapper, sha = load_swapper(INSIGHTFACE_PROVIDERS)
    selfie = read(SELFIE)
    src = insight_face(pipe.preprocessor, selfie, with_embedding=True)
    WORK.mkdir(parents=True, exist_ok=True)

    out = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed, "trials": args.trials, "n_targets": args.n_targets,
        "identity_id": IDENTITY_ID, "identity_name": name, "template_embeddings": n_emb,
        "swapper_url": SWAPPER_URL, "swapper_sha256": sha,
        "thresholds": {"t_sim": settings.t_sim, "t_fake": settings.t_fake, "t_fake_alt": T_FAKE_ALT,
                       "interval_ms": settings.challenge_capture_interval_ms,
                       "yaw_deg": settings.liveness_yaw_deg, "pitch_deg": settings.liveness_pitch_deg},
        "detector": pipe.detector_name,
        "selfie_baseline": verify_row(pipe, template, selfie, {}),
    }
    print("selfie baseline:", out["selfie_baseline"], flush=True)
    if not args.skip_a:
        t0 = time.time()
        out["attack_a"] = attack_a(pipe, template, swapper, src, enrolled, args.n_targets, args.seed)
        if out["attack_a"]:
            out["attack_a"]["seconds"] = round(time.time() - t0)
            print("A:", out["attack_a"]["summary"], flush=True)
    if not args.skip_a and not args.skip_a2:
        # A2: a source photo that is not the enrolment image (first video frame, frontal)
        vsrc_path = WORK / "source_video_frame.jpg"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(VIDEO), "-vf", f"scale=-2:{args.video_height}",
                        "-frames:v", "1", "-q:v", "2", str(vsrc_path)], check=True)
        vsrc_img = read(vsrc_path)
        vsrc = insight_face(pipe.preprocessor, vsrc_img, with_embedding=True)
        out["video_source_baseline"] = verify_row(pipe, template, vsrc_img, {})
        t0 = time.time()
        out["attack_a_video_source"] = attack_a(pipe, template, swapper, vsrc, enrolled, args.n_targets,
                                                args.seed, tag="videosrc")
        if out["attack_a_video_source"]:
            out["attack_a_video_source"]["seconds"] = round(time.time() - t0)
            print("A2:", out["attack_a_video_source"]["summary"], flush=True)
    if not args.skip_b:
        t0 = time.time()
        out["attack_b"] = attack_b(pipe, template, swapper, src, args.trials, args.seed, args.video_height)
        if out["attack_b"]:
            out["attack_b"]["seconds"] = round(time.time() - t0)
            for lab in ("original", "swapped"):
                print(f"B {lab}:", out["attack_b"][lab]["exhaustive_summary"]["decisions"],
                      out["attack_b"][lab]["random_summary"]["decisions"], flush=True)
    if not args.skip_c:
        out["attack_c"] = attack_c(pipe, template)
        if out["attack_c"]:
            print("C:", out["attack_c"]["summary"], flush=True)
    out["runtime_s"] = round(time.time() - t_start)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for lab in ("original", "swapped"):   # keep the json small: summaries + random trials only
        if out.get("attack_b"):
            out["attack_b"][lab].pop("exhaustive_trials", None)
    out["figure"] = "report/figures/deepfake_pfake_hist.png" if figure(out, FIG_DIR / "deepfake_pfake_hist.png") else None
    (REPORT_DIR / "deepfake_attack.json").write_text(json.dumps(out, indent=1, default=str))
    write_md(render_md(out))
    print(render_md(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
