"""Simulated presentation attacks against the login liveness challenge (no server).

Runs the real pipeline directly and the SAME decision function as POST /api/login
(app.ml.login.evaluate_login), with random challenges from app.ml.liveness.random_steps.
Templates are built from the seed manifest's enrolment images (data/seed_manifest.json,
same images `make seed` enrolled), and attack photos are that person's held-out probes.

Scenarios (each N trials, a trial = one random challenge + one frame sequence):
  L1-static    the same photo x12 frames (photo held perfectly still / static injection)
  L1-handheld  the same photo x12 with small random affine wobble (+-3 deg, +-3% scale,
               +-8 px), brightness +-10 and sensor noise: a hand-held print
  L1-tilt      ADAPTIVE attacker: follows the challenge by tilting the print about its
               vertical axis (yaw steps) or horizontal axis (pitch steps) up to 30 deg
               (pinhole perspective warp); direction chosen with the calibration below
  L2-replay    a fixed "recording": held-out LFW photos of the person ordered
               frontal -> turned left -> frontal -> turned right -> frontal, replayed
               unchanged against fresh random challenges
Plus: a yaw/pitch-vs-tilt calibration curve for a printed photo, and for L2 the exact
per-challenge outcome of each recording (every possible challenge).

Liveness design comparison (on by default, --no-compare to skip; code at the end of this file):
the same attacks and simulated genuine users evaluated under several challenge designs
(steps per challenge, pitch-step yaw gate, late window), all through evaluate_login:
  L2-video     Cody's real 15.7 s head-turn phone video (data/user_photos/cody_headturns.mov),
               sampled every 300 ms, every start offset x every challenge
  L2-sweep     pose-level: a natural recording of all four moves in a random order (built
               from the real head-turn profiles in that video), random start offset
  genuine      pose-level: a user who follows each prompt after a 0.3-0.8 s reaction delay,
               with the real head-turn profiles, random amplitude/duration, pose noise
  genuine-video  the same user model, but the frames are the real video frames (real
               embeddings and P(fake)), challenges without look_down (not in the video)

Usage (from backend/):
    uv run python ../scripts/attack_sim.py               # 20 trials per scenario
    uv run python ../scripts/attack_sim.py --trials 40 --people 5
    uv run python ../scripts/attack_sim.py --out attack_sim_hardened
Outputs: report/<out>.json, report/<out>.md (default out: attack_sim)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone

import _common as C
import cv2
import numpy as np

from app.config import settings  # noqa: E402
from app.ml.interfaces import NoFaceError, make_template  # noqa: E402
from app.ml.liveness import all_challenges, random_steps  # noqa: E402
from app.ml.login import evaluate_login  # noqa: E402
from app.schemas import Decision  # noqa: E402

REPORT_DIR = C.ROOT / "report"
W, H = 640, 480          # webcam frame
PHOTO = 400              # LFW 250x250 photo scaled to this, centred in the frame
FOCAL = 600.0            # pinhole focal length (px) for the tilt warp
N_FRAMES = 12
DECISIONS = [d.value for d in Decision]


# ---------------------------------------------------------------- frame synthesis
def to_frame(photo: np.ndarray, bg: int = 90) -> np.ndarray:
    frame = np.full((H, W, 3), bg, np.uint8)
    p = cv2.resize(photo, (PHOTO, PHOTO), interpolation=cv2.INTER_CUBIC)
    y0, x0 = (H - PHOTO) // 2, (W - PHOTO) // 2
    frame[y0:y0 + PHOTO, x0:x0 + PHOTO] = p
    return frame


def jpg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    return buf.tobytes()


def wobble(frame: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Small hand-held motion: rotation, scale, shift, brightness, sensor noise."""
    ang = rng.uniform(-3, 3)
    sc = rng.uniform(0.97, 1.03)
    tx, ty = rng.uniform(-8, 8, size=2)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, sc)
    M[:, 2] += (tx, ty)
    out = cv2.warpAffine(frame, M, (W, H), borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    out += rng.uniform(-10, 10) + rng.normal(0, 2.0, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def tilt(frame: np.ndarray, deg: float, axis: str) -> np.ndarray:
    """Rotate the (planar) photo about its vertical ('y') or horizontal ('x') axis through
    the frame centre by `deg`, seen by a pinhole camera; positive deg = right / top edge
    moves away from the camera."""
    th = np.deg2rad(deg)
    cx, cy = W / 2, H / 2
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = []
    for x, y in src:
        X, Y = x - cx, y - cy
        if axis == "y":
            Xr, Yr, Z = X * np.cos(th), Y, FOCAL + X * np.sin(th)
        else:
            Xr, Yr, Z = X, Y * np.cos(th), FOCAL - Y * np.sin(th)
        dst.append([cx + FOCAL * Xr / Z, cy + FOCAL * Yr / Z])
    M = cv2.getPerspectiveTransform(src, np.float32(dst))
    return cv2.warpPerspective(frame, M, (W, H), borderValue=(90, 90, 90))


# ---------------------------------------------------------------- helpers
def load(path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise RuntimeError(f"cannot read {path}")
    return img


def pose_of(pipe, img: np.ndarray):
    pre = pipe.preprocessor
    try:
        f = pre.detect(img)
    except NoFaceError:
        return None
    return pre.head_pose(img, f)


def run_trial(pipe, template, steps, frames_bgr, label, extra=None) -> dict:
    frames = [jpg(f) for f in frames_bgr]
    return evaluate_frames(pipe, template, steps, frames, label, extra)


def evaluate_frames(pipe, template, steps, frames, label, extra=None, seq=None, cfg=None) -> dict:
    cfg = cfg or settings
    if seq is None:
        seq = pipe.analyze_sequence(frames, cfg.login_fake_frames)
    ts = [i * cfg.challenge_capture_interval_ms for i in range(len(seq.frames))]
    ev = evaluate_login(seq, template, steps, ts, cfg)
    out = {
        "scenario": label,
        "steps": list(steps),
        "decision": ev.decision.value,
        "liveness_passed": ev.liveness.passed,
        "liveness_reason": ev.liveness.reason,
        "similarity": ev.similarity,
        "similarity_min": ev.similarity_min,
        "fake_probability": ev.fake_probability,
        "frame_motion": ev.liveness.frame_motion,
        "frames_with_face": ev.frames_with_face,
        "frames": ev.frames_received,
        "yaw": ev.liveness.yaw,
        "pitch": ev.liveness.pitch,
    }
    out.update(extra or {})
    return out


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    dec = Counter(r["decision"] for r in rows)
    reasons = Counter(r["liveness_reason"] for r in rows if not r["liveness_passed"])

    def mean(k):
        v = [r[k] for r in rows if r[k] is not None]
        return round(float(np.mean(v)), 3) if v else None

    return {
        "trials": n,
        "decisions": {d: dec.get(d, 0) for d in DECISIONS},
        "liveness_pass": sum(r["liveness_passed"] for r in rows),
        "accept_rate": round(dec.get("ACCEPT", 0) / n, 3) if n else None,
        "liveness_pass_rate": round(sum(r["liveness_passed"] for r in rows) / n, 3) if n else None,
        "mean_similarity": mean("similarity"),
        "mean_similarity_min": mean("similarity_min"),
        "mean_fake_probability": mean("fake_probability"),
        "mean_frame_motion": mean("frame_motion"),
        "liveness_fail_reasons": dict(reasons.most_common()),
    }


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=20, help="trials per scenario")
    ap.add_argument("--people", type=int, default=4, help="enrolled people to attack")
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--out", default="attack_sim", help="output name in report/ (.json/.md)")
    ap.add_argument("--no-compare", action="store_true", help="skip the liveness design comparison")
    ap.add_argument("--genuine-trials", type=int, default=2000, help="pose-level trials per design")
    ap.add_argument("--compare-only", action="store_true",
                    help="only the liveness design comparison (no LFW data needed; the LFW replay "
                         "recordings' poses are read from report/attack_sim.json)")
    args = ap.parse_args()
    if args.compare_only:
        return compare_only(args)

    if not C.SEED_MANIFEST.exists():
        print(f"missing {C.SEED_MANIFEST}; run `make seed` (or seed_enroll.py --dry-run)", file=sys.stderr)
        return 2
    manifest = json.loads(C.SEED_MANIFEST.read_text())
    people = manifest["people"][: args.people]
    rng = random.Random(args.seed)
    nrng = np.random.default_rng(args.seed)

    from app.ml.pipeline import load_pipeline

    print("loading pipeline ...", flush=True)
    pipe = load_pipeline()

    # templates from the enrolment images (what the DB holds after `make seed`)
    templates, probes = {}, {}
    for p in people:
        embs = []
        for rel in p["enroll_images"]:
            try:
                embs.append(pipe.analyze(jpg(load(C.DATA_DIR / rel))).embedding)
            except NoFaceError:
                pass
        templates[p["lfw_name"]] = make_template(embs)
        probes[p["lfw_name"]] = [C.DATA_DIR / rel for rel in p["probe_images"]]
    names = list(templates)
    print(f"people: {', '.join(names)}", flush=True)

    # pose of the probe photos (for picking frontal attack photos and building L2)
    t0 = time.time()
    probe_pose: dict[str, list[tuple]] = {}
    for name in names:
        lst = []
        for path in probes[name][:150]:
            ps = pose_of(pipe, to_frame(load(path)))
            if ps is not None:
                lst.append((path, ps[0], ps[1]))
        probe_pose[name] = lst
    print(f"probe poses: {sum(map(len, probe_pose.values()))} photos in {time.time() - t0:.0f}s", flush=True)

    def frontal_photo(name):
        cands = [(path, y, p) for path, y, p in probe_pose[name] if abs(y) < 8 and abs(p) < 10]
        return load(rng.choice(cands)[0])

    results: dict[str, list[dict]] = {}
    latencies = []

    # ---- calibration: estimated pose of a tilted printed photo
    calib = {"yaw_vs_tilt_y": {}, "pitch_vs_tilt_x": {}, "yaw_vs_tilt_x": {}, "pitch_vs_tilt_y": {}}
    angles = [-45, -30, -20, -10, 0, 10, 20, 30, 45]
    calib_photos = [frontal_photo(n) for n in names]
    for a in angles:
        ys, ps, ys_x, ps_y = [], [], [], []
        for ph in calib_photos:
            fr = to_frame(ph)
            r = pose_of(pipe, tilt(fr, a, "y"))
            if r:
                ys.append(r[0]); ps_y.append(r[1])
            r = pose_of(pipe, tilt(fr, a, "x"))
            if r:
                ps.append(r[1]); ys_x.append(r[0])
        calib["yaw_vs_tilt_y"][a] = round(float(np.mean(ys)), 1) if ys else None
        calib["pitch_vs_tilt_y"][a] = round(float(np.mean(ps_y)), 1) if ps_y else None
        calib["pitch_vs_tilt_x"][a] = round(float(np.mean(ps)), 1) if ps else None
        calib["yaw_vs_tilt_x"][a] = round(float(np.mean(ys_x)), 1) if ys_x else None
    print("calibration yaw vs vertical-axis tilt:", calib["yaw_vs_tilt_y"], flush=True)
    print("calibration pitch vs horizontal-axis tilt:", calib["pitch_vs_tilt_x"], flush=True)
    # direction of tilt that pushes the estimate toward + (yaw: user's left; pitch: up)
    yaw_dir = 1 if (calib["yaw_vs_tilt_y"][30] or 0) > (calib["yaw_vs_tilt_y"][-30] or 0) else -1
    pitch_dir = 1 if (calib["pitch_vs_tilt_x"][30] or 0) > (calib["pitch_vs_tilt_x"][-30] or 0) else -1

    def timed(fn, *a, **k):
        t = time.perf_counter()
        r = fn(*a, **k)
        latencies.append(time.perf_counter() - t)
        return r

    # ---- L1-static
    rows = []
    for i in range(args.trials):
        name = names[i % len(names)]
        fr = to_frame(frontal_photo(name))
        rows.append(timed(run_trial, pipe, templates[name], random_steps(rng), [fr] * N_FRAMES,
                          "L1-static", {"person": name}))
    results["L1-static"] = rows
    print("L1-static", summarize(rows)["decisions"], flush=True)

    # ---- L1-handheld
    rows, handheld_yaw_dev = [], []
    for i in range(args.trials):
        name = names[i % len(names)]
        fr = to_frame(frontal_photo(name))
        frames = [wobble(fr, nrng) for _ in range(N_FRAMES)]
        r = timed(run_trial, pipe, templates[name], random_steps(rng), frames, "L1-handheld",
                  {"person": name})
        ys = [y for y in r["yaw"] if y is not None]
        ps = [p for p in r["pitch"] if p is not None]
        if ys:
            r["yaw_range"] = round(max(ys) - min(ys), 2)
            r["pitch_range"] = round(max(ps) - min(ps), 2)
            handheld_yaw_dev.append((r["yaw_range"], r["pitch_range"]))
        rows.append(r)
    results["L1-handheld"] = rows
    print("L1-handheld", summarize(rows)["decisions"], flush=True)

    # ---- L1-tilt (adaptive: follows the challenge)
    rows = []
    for i in range(args.trials):
        name = names[i % len(names)]
        steps = random_steps(rng)
        fr = to_frame(frontal_photo(name))
        seq_angles: list[tuple[float, str]] = [(0, "y")] * 3
        for s in steps:
            axis = "y" if s in ("turn_left", "turn_right") else "x"
            sign = (yaw_dir if s == "turn_left" else -yaw_dir) if axis == "y" else \
                   (pitch_dir if s == "look_up" else -pitch_dir)
            seq_angles += [(sign * a, axis) for a in (10, 20, 30, 30, 20, 10)] + [(0, "y")]
        frames = [wobble(tilt(fr, a, ax), nrng) for a, ax in seq_angles][: settings.challenge_max_frames]
        rows.append(timed(run_trial, pipe, templates[name], steps, frames, "L1-tilt",
                          {"person": name}))
    results["L1-tilt"] = rows
    print("L1-tilt", summarize(rows)["decisions"], flush=True)

    # ---- L2-replay: one fixed recording per person, replayed against random challenges
    T = settings.liveness_yaw_deg
    recordings, rec_info = {}, {}
    for name in names:
        pp = probe_pose[name]
        front = sorted([x for x in pp if abs(x[1]) < 6 and abs(x[2]) < 10], key=lambda x: abs(x[1]))
        left = sorted([x for x in pp if x[1] >= T + 2 and abs(x[2]) < 15], key=lambda x: x[1])
        right = sorted([x for x in pp if x[1] <= -T - 2 and abs(x[2]) < 15], key=lambda x: -x[1])
        mid_l = sorted([x for x in pp if 8 <= x[1] < T and abs(x[2]) < 15], key=lambda x: x[1])
        mid_r = sorted([x for x in pp if -T < x[1] <= -8 and abs(x[2]) < 15], key=lambda x: -x[1])
        if len(front) < 5 or not left or not right:
            print(f"  L2: {name} lacks turned photos (left {len(left)}, right {len(right)}); skipped")
            continue
        seq = (front[:3] + mid_l[:1] + left[:2] + mid_l[1:2] + front[3:4]
               + mid_r[:1] + right[:2] + mid_r[1:2] + front[4:5])
        frames = [jpg(to_frame(load(x[0]))) for x in seq]
        recordings[name] = (frames, pipe.analyze_sequence(frames, settings.login_fake_frames))
        rec_info[name] = [{"photo": x[0].name, "yaw": round(x[1], 1), "pitch": round(x[2], 1)} for x in seq]
    rows = []
    rec_names = list(recordings)
    for i in range(args.trials if rec_names else 0):
        name = rec_names[i % len(rec_names)]
        frames, seq = recordings[name]
        rows.append(evaluate_frames(pipe, templates[name], random_steps(rng), frames, "L2-replay",
                                    {"person": name}, seq=seq))
    results["L2-replay"] = rows
    print("L2-replay", summarize(rows)["decisions"], flush=True)
    # ---- L2-replay-unsynced: the same recordings, but the attacker cannot start playback
    # exactly when the prompts start, so the replay begins 0-2 s late (0-8 extra frontal
    # frames at 250 ms). With per-step timing windows the head turns must line up with the
    # moment each prompt is shown, not just come in the right order.
    from dataclasses import replace as _replace
    rows = []
    for i in range(args.trials if rec_names else 0):
        name = rec_names[i % len(rec_names)]
        frames, seq = recordings[name]
        d = rng.randint(0, 8)
        padded = _replace(seq, frames=[seq.frames[0]] * d + list(seq.frames),
                          fake_frames=[j + d for j in seq.fake_frames])
        rows.append(evaluate_frames(pipe, templates[name], random_steps(rng), [frames[0]] * d + frames,
                                    "L2-replay-unsynced", {"person": name, "delay_frames": d}, seq=padded))
    results["L2-replay-unsynced"] = rows
    print("L2-replay-unsynced", summarize(rows)["decisions"], flush=True)
    # the challenges the recordings match (start with left->right), at every start delay
    matching = [c for c in all_challenges(settings.challenge_steps) if c[:2] == ("turn_left", "turn_right")]
    delay_live = {}
    for d in range(0, 9):
        ok = []
        for name, (frames, seq) in recordings.items():
            padded = _replace(seq, frames=[seq.frames[0]] * d + list(seq.frames),
                              fake_frames=[j + d for j in seq.fake_frames])
            for steps in matching:
                r = evaluate_frames(pipe, templates[name], steps,
                                    [frames[0]] * d + frames, "L2-delay", seq=padded)
                ok.append(r["liveness_passed"])
        delay_live[d * settings.challenge_capture_interval_ms] = f"{sum(ok)}/{len(ok)}"
    print("L2 left->right liveness pass by start delay (ms):", delay_live, flush=True)
    results_delay = delay_live

    # exhaustive: every possible challenge against every recording
    per_challenge = {}
    for steps in all_challenges(settings.challenge_steps):
        key = "->".join(steps)
        per_challenge[key] = {}
        for name, (frames, seq) in recordings.items():
            r = evaluate_frames(pipe, templates[name], steps, frames, "L2-replay", seq=seq)
            per_challenge[key][name] = {"decision": r["decision"], "liveness": r["liveness_passed"]}
    l2_live = [v["liveness"] for d in per_challenge.values() for v in d.values()]
    l2_exhaustive_rate = round(sum(l2_live) / len(l2_live), 3) if l2_live else None

    comparison = None
    if not args.no_compare:
        lfw_poses = {k: [(x["yaw"], x["pitch"]) for x in v] for k, v in rec_info.items()}
        comparison = run_comparison(pipe, lfw_poses, args.seed, args.genuine_trials)

    # ---------------------------------------------------------------- report
    summary = {k: summarize(v) for k, v in results.items() if v}
    hh = np.array(handheld_yaw_dev) if handheld_yaw_dev else np.zeros((0, 2))
    out = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "people": names,
        "trials_per_scenario": args.trials,
        "seed": args.seed,
        "thresholds": {
            "t_sim": settings.t_sim, "t_fake": settings.t_fake,
            "yaw_deg": settings.liveness_yaw_deg, "pitch_deg": settings.liveness_pitch_deg,
            "frontal_deg": settings.liveness_frontal_deg, "min_motion": settings.liveness_min_motion,
            "challenge_steps": settings.challenge_steps,
            "n_challenges": len(all_challenges(settings.challenge_steps)),
            "pitch_max_yaw_deg": settings.liveness_pitch_max_yaw_deg,
            "window_early_s": settings.liveness_window_early_s,
            "window_late_s": settings.liveness_window_late_s,
            "hold_s": settings.challenge_hold_frontal_s, "step_s": settings.challenge_step_seconds,
        },
        "summary": summary,
        "tilt_calibration": calib,
        "tilt_direction": {"yaw_dir": yaw_dir, "pitch_dir": pitch_dir},
        "handheld_pose_range": {
            "yaw_range_mean": round(float(hh[:, 0].mean()), 2) if len(hh) else None,
            "yaw_range_max": round(float(hh[:, 0].max()), 2) if len(hh) else None,
            "pitch_range_mean": round(float(hh[:, 1].mean()), 2) if len(hh) else None,
            "pitch_range_max": round(float(hh[:, 1].max()), 2) if len(hh) else None,
        },
        "l2_recordings": rec_info,
        "l2_per_challenge": per_challenge,
        "l2_exhaustive_liveness_pass_rate": l2_exhaustive_rate,
        "l2_left_right_pass_by_delay_ms": results_delay,
        "sequence_latency_s": {
            "mean": round(float(np.mean(latencies)), 3) if latencies else None,
            "max": round(float(np.max(latencies)), 3) if latencies else None,
            "frames": N_FRAMES,
        },
        "comparison": comparison,
        "trials": results,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    jp, mp = REPORT_DIR / f"{args.out}.json", REPORT_DIR / f"{args.out}.md"
    jp.write_text(json.dumps(out, indent=2, default=str))
    md = render_md(out)
    if comparison:
        md += "\n" + render_comparison_md(comparison)
    mp.write_text(md)
    print()
    print(md)
    print(f"wrote {jp} and {mp}")
    return 0


def render_md(o: dict) -> str:
    th = o["thresholds"]
    L = [
        "# Attack simulation: login liveness challenge",
        "",
        f"Generated {o['created_at']} by scripts/attack_sim.py. "
        f"People: {', '.join(o['people'])}. {o['trials_per_scenario']} trials per scenario, seed {o['seed']}.",
        f"Thresholds: t_sim {th['t_sim']}, t_fake {th['t_fake']}, yaw {th['yaw_deg']} deg, "
        f"pitch {th['pitch_deg']} deg, frontal {th['frontal_deg']} deg, min motion {th['min_motion']}; "
        f"{th['challenge_steps']}-step challenges ({th['n_challenges']} orderings), pitch-step yaw gate "
        f"{th['pitch_max_yaw_deg']} deg, windows -{th['window_early_s']}/+{th['window_late_s']} s.",
        "Same decision function as POST /api/login (app.ml.login.evaluate_login); decision order "
        "NO_FACE > REJECT_FAKE > REJECT_MISMATCH > REJECT_LIVENESS > ACCEPT, so a liveness failure "
        "is only visible as the decision when the face and fake checks pass. "
        "`live` = liveness passed regardless of the other checks.",
        "",
        "| scenario | trials | ACCEPT | REJECT_LIVENESS | REJECT_FAKE | REJECT_MISMATCH | NO_FACE | live | mean sim | mean P(fake) | mean motion |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k, s in o["summary"].items():
        d = s["decisions"]
        L.append(
            f"| {k} | {s['trials']} | {d['ACCEPT']} | {d['REJECT_LIVENESS']} | {d['REJECT_FAKE']} | "
            f"{d['REJECT_MISMATCH']} | {d['NO_FACE']} | {s['liveness_pass']}/{s['trials']} | "
            f"{s['mean_similarity']} | {s['mean_fake_probability']} | {s['mean_frame_motion']} |"
        )
    L += ["", "Liveness failure reasons:", ""]
    for k, s in o["summary"].items():
        L.append(f"- **{k}**: " + (", ".join(f"{r} x{n}" for r, n in s["liveness_fail_reasons"].items()) or "none"))
    c = o["tilt_calibration"]
    L += [
        "",
        "## Tilting a printed photo (calibration, mean over the frontal photos)",
        "",
        "| tilt (deg) | " + " | ".join(str(a) for a in c["yaw_vs_tilt_y"]) + " |",
        "|---|" + "---|" * len(c["yaw_vs_tilt_y"]),
        "| est. yaw, vertical-axis tilt | " + " | ".join(str(v) for v in c["yaw_vs_tilt_y"].values()) + " |",
        "| est. pitch, vertical-axis tilt | " + " | ".join(str(v) for v in c["pitch_vs_tilt_y"].values()) + " |",
        "| est. pitch, horizontal-axis tilt | " + " | ".join(str(v) for v in c["pitch_vs_tilt_x"].values()) + " |",
        "| est. yaw, horizontal-axis tilt | " + " | ".join(str(v) for v in c["yaw_vs_tilt_x"].values()) + " |",
        "",
        f"Hand-held wobble (+-3 deg in-plane, +-3% scale): estimated yaw range within a sequence "
        f"mean {o['handheld_pose_range']['yaw_range_mean']} / max {o['handheld_pose_range']['yaw_range_max']} deg, "
        f"pitch range mean {o['handheld_pose_range']['pitch_range_mean']} / max {o['handheld_pose_range']['pitch_range_max']} deg.",
        "",
        "## L2 replay: start delay vs the matching challenges (starting turn_left -> turn_right)",
        "",
        "Liveness passes / recordings when playback starts this late relative to the prompts:",
        "",
        "| delay (ms) | " + " | ".join(str(k) for k in o["l2_left_right_pass_by_delay_ms"]) + " |",
        "|---|" + "---|" * len(o["l2_left_right_pass_by_delay_ms"]),
        "| live | " + " | ".join(o["l2_left_right_pass_by_delay_ms"].values()) + " |",
        "",
        "## L2 replay: every challenge against every recording (playback synced to the prompts)",
        "",
        f"Exhaustive liveness pass rate: {o['l2_exhaustive_liveness_pass_rate']} "
        f"(for a recording with one left->right turn the design expectation is "
        f"{'1' if th['challenge_steps'] == 2 else '0'} of the {len(o['l2_per_challenge'])} possible challenges).",
        "",
        "| challenge | " + " | ".join(o["l2_recordings"]) + " |",
        "|---|" + "---|" * len(o["l2_recordings"]),
    ]
    for key, per in o["l2_per_challenge"].items():
        L.append(f"| {key} | " + " | ".join(
            f"{'live' if v['liveness'] else '-'} / {v['decision']}" for v in per.values()) + " |")
    L += [
        "",
        f"Multi-frame analysis latency ({o['sequence_latency_s']['frames']} frames, 640x480): "
        f"mean {o['sequence_latency_s']['mean']} s, max {o['sequence_latency_s']['max']} s.",
        "",
    ]
    return "\n".join(L)


# ================================================================ liveness design comparison
VIDEO = C.DATA_DIR / "user_photos" / "cody_headturns.mov"
VIDEO_IDENTITY = 11          # "Cody Kandarian" in data/faceguard.db
VIDEO_STEP_MS = 300          # same sampling as the Milestone 2 replay test (53 frames)
VIDEO_MAX_WIDTH = 960        # the login page sends frames at most 960 px wide
# Moves in the video (frame ranges at 300 ms, start and end near frontal): a right turn to
# yaw -84, a left turn to +80, and a look up to pitch +45. At |yaw| > 75 the pose estimate
# also reports pitch +17..+31 (spurious).
SEGMENTS = {"turn_right": (5, 21), "turn_left": (24, 37), "look_up": (41, 50)}
FRONTAL_SRC = [0, 1, 2, 3, 4, 22, 23, 38, 39, 40]

# (name, settings overrides). "main" = the design on main before this branch.
DESIGNS = [
    ("main: 2 steps", {"challenge_steps": 2, "liveness_pitch_max_yaw_deg": None, "liveness_window_late_s": 0.8}),
    ("2 steps + pitch gate", {"challenge_steps": 2, "liveness_pitch_max_yaw_deg": 25.0, "liveness_window_late_s": 0.8}),
    ("3 steps", {"challenge_steps": 3, "liveness_pitch_max_yaw_deg": None, "liveness_window_late_s": 0.8}),
    ("3 steps + pitch gate", {"challenge_steps": 3, "liveness_pitch_max_yaw_deg": 25.0, "liveness_window_late_s": 0.8}),
    ("3 steps + gate + late 0.5 s", {"challenge_steps": 3, "liveness_pitch_max_yaw_deg": 25.0, "liveness_window_late_s": 0.5}),
]


def n_capture_frames(cfg) -> int:
    """Frames over hold + steps * step_s at the capture interval (both ends included, as in
    the Milestone 2 replay test: 26 frames for 2 steps, 36 for 3)."""
    total = (cfg.challenge_hold_frontal_s + cfg.challenge_steps * cfg.challenge_step_seconds) * 1000
    return int(total // cfg.challenge_capture_interval_ms) + 1


def design_cfg(over: dict):
    cfg = settings.model_copy(update=over)
    return cfg.model_copy(update={"challenge_max_frames": max(cfg.challenge_max_frames, n_capture_frames(cfg))})


def video_template():
    import sqlite3
    db = sqlite3.connect(f"file:{C.DATA_DIR / 'faceguard.db'}?mode=ro", uri=True)
    rows = db.execute("SELECT vector FROM embeddings WHERE identity_id = ?", (VIDEO_IDENTITY,)).fetchall()
    db.close()
    if not rows:
        return None
    return make_template([np.frombuffer(r[0], dtype=np.float32).copy() for r in rows])


def analyze_video(pipe):
    """Per-frame analysis of the video sampled every 300 ms (P(fake) on every frame, so any
    window's 'max over its 3 most frontal frames' can be assembled without re-running)."""
    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = {}
    t = 0
    while round(t / 1000 * fps) < n_src:
        want.setdefault(round(t / 1000 * fps), len(want))
        t += VIDEO_STEP_MS
    imgs = [None] * len(want)
    i = 0
    while i <= max(want):
        if not cap.grab():
            break
        if i in want:
            ok, fr = cap.retrieve()
            if not ok:
                break
            h, w = fr.shape[:2]
            if w > VIDEO_MAX_WIDTH:
                fr = cv2.resize(fr, (VIDEO_MAX_WIDTH, round(h * VIDEO_MAX_WIDTH / w)), interpolation=cv2.INTER_AREA)
            imgs[want[i]] = fr
        i += 1
    cap.release()
    imgs = [im for im in imgs if im is not None]
    cache = []
    for j, im in enumerate(imgs):
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])
        fa, crop, fake_crop, _t = pipe._analyze_frame(j, buf.tobytes())
        p = float(pipe.detector.predict(fake_crop)[0]) if fa.has_face else None
        cache.append((fa, crop, p))
    return cache


def assemble(cache, src: list[int]):
    """SequenceAnalysis for the frames cache[src[0]], cache[src[1]], ... (repeats allowed),
    exactly as analyze_sequence would build it (P(fake) = max over the 3 most frontal)."""
    from dataclasses import replace as _r

    from app.ml.interfaces import SequenceAnalysis, most_frontal
    from app.ml.liveness import frame_motion

    frames = [_r(cache[s][0], index=j, fake_probability=None) for j, s in enumerate(src)]
    idx = most_frontal(frames, settings.login_fake_frames)
    probs = [cache[src[j]][2] for j in idx]
    for j, p in zip(idx, probs):
        frames[j].fake_probability = p
    return SequenceAnalysis(frames=frames, fake_probability=max(probs) if probs else None,
                            fake_frames=idx, frame_motion=frame_motion([cache[s][1] for s in src]))


def _rates(rows):
    n = len(rows)
    live = sum(r["live"] for r in rows)
    acc = sum(r["decision"] == "ACCEPT" for r in rows)
    return {"n": n, "live": live, "accept": acc,
            "live_rate": round(live / n, 4) if n else None, "accept_rate": round(acc / n, 4) if n else None}


def _eval(seq, template, steps, ts, cfg):
    ev = evaluate_login(seq, template, steps, ts, cfg)
    return {"decision": ev.decision.value, "live": ev.liveness.passed, "reason": ev.liveness.reason}


def video_replay(cache, template, cfg) -> dict:
    """Every start offset x every challenge (frames fed straight in, the strongest replay)."""
    W = n_capture_frames(cfg)
    ts = [i * cfg.challenge_capture_interval_ms for i in range(W)]
    rows, by_ch = [], Counter()
    for o in range(0, len(cache) - W + 1):
        seq = assemble(cache, list(range(o, o + W)))
        for steps in all_challenges(cfg.challenge_steps):
            r = _eval(seq, template, steps, ts, cfg)
            rows.append(r)
            if r["live"]:
                by_ch["->".join(steps)] += 1
    out = _rates(rows)
    out.update({"offsets": len(cache) - W + 1, "window_frames": W,
                "challenges": len(all_challenges(cfg.challenge_steps)),
                "decisions": dict(Counter(r["decision"] for r in rows)),
                "live_by_challenge": dict(by_ch.most_common())})
    return out


# ---- pose-level movement model built from the real head-turn profiles in the video
def move_profiles(cache):
    yaw = np.array([fa.yaw if fa.has_face else np.nan for fa, _, _ in cache], float)
    pitch = np.array([fa.pitch if fa.has_face else np.nan for fa, _, _ in cache], float)
    base_p = float(np.nanmedian(pitch[FRONTAL_SRC]))
    prof = {m: (yaw[a:b + 1].copy(), pitch[a:b + 1].copy(), list(range(a, b + 1)))
            for m, (a, b) in SEGMENTS.items()}
    uy, up, _ = prof["look_up"]
    prof["look_down"] = (uy.copy(), 2 * base_p - up, None)   # mirrored look-up (not in the video)
    return prof, base_p


def _move_plan(rng: np.random.Generator, moves, onsets):
    """[(onset, duration, move, yaw scale, pitch scale)]"""
    plan = []
    for m, t0 in zip(moves, onsets):
        dur = rng.uniform(1.5, 2.7)                       # turn and come back
        ys = rng.uniform(0.25, 1.0)                       # peak yaw ~21-84 deg
        ps = rng.uniform(0.4, 1.0)                        # peak pitch ~16-45 deg (threshold 15)
        plan.append((t0, dur, m, ys, ps))
    return plan


def _sample(prof, base_p, plan, ts_s, rng, noise=1.0):
    """yaw/pitch per timestamp (+ the source video frame index, None if not from the video).
    The most recent move whose onset has passed is the one being performed."""
    yaw, pitch, src = [], [], []
    for t in ts_s:
        act = [p for p in plan if p[0] <= t < p[0] + p[1]]
        if act:
            t0, dur, m, ys, ps = act[-1]
            py, pp, psrc = prof[m]
            u = (t - t0) / dur * (len(py) - 1)
            y = float(np.interp(u, np.arange(len(py)), py))
            pt = float(np.interp(u, np.arange(len(pp)), pp))
            y *= ys
            pt = base_p + (pt - base_p) * (ps if m in ("look_up", "look_down") else ys)
            s = None if psrc is None else psrc[round(u)]
        else:
            y, pt, s = 0.0, base_p, int(rng.choice(FRONTAL_SRC))
        yaw.append(y + rng.normal(0, noise))
        pitch.append(pt + rng.normal(0, noise))
        src.append(s)
    return yaw, pitch, src


def _timestamps(cfg, rng, n):
    iv = cfg.challenge_capture_interval_ms
    return [max(0.0, i * iv + (rng.uniform(-20, 20) if i else 0.0)) for i in range(n)]


def genuine_pose(prof, base_p, cfg, rng, trials, react=(0.3, 0.8)) -> dict:
    """A live user following each prompt. Liveness only (pose level), every challenge type."""
    from app.ml.liveness import LivenessConfig, evaluate_liveness
    lc = LivenessConfig.from_settings(cfg)
    n = n_capture_frames(cfg)
    chs = all_challenges(cfg.challenge_steps)
    ok, reasons = 0, Counter()
    for _ in range(trials):
        steps = chs[rng.integers(len(chs))]
        onsets = [cfg.challenge_hold_frontal_s + k * cfg.challenge_step_seconds + rng.uniform(*react)
                  for k in range(len(steps))]
        ts = _timestamps(cfg, rng, n)
        y, p, _ = _sample(prof, base_p, _move_plan(rng, steps, onsets), [t / 1000 for t in ts], rng)
        r = evaluate_liveness(steps, y, p, 8.0, ts, lc)
        ok += r.passed
        if not r.passed:
            reasons[r.reason] += 1
    return {"n": trials, "live": ok, "live_rate": round(ok / trials, 4),
            "fail_reasons": dict(reasons.most_common(4))}


def _capped_src(cache, move, cap_deg):
    """Source frames of a move with the head turned at most cap_deg: frames past the cap are
    replaced by the last frame within it on the same side of the peak (a smaller turn)."""
    a, b = SEGMENTS[move]
    src = list(range(a, b + 1))
    ang = [abs(cache[i][0].yaw) if move != "look_up" else cache[i][0].pitch for i in src]
    peak = int(np.argmax(ang))
    out = list(src)
    for k in range(len(src)):
        if ang[k] > cap_deg:
            side = range(k, -1, -1) if k <= peak else range(k, len(src))
            j = next((j for j in side if ang[j] <= cap_deg), k)
            out[k] = src[j]
    return out


def genuine_video(cache, prof, base_p, template, cfg, rng, trials, cap=(None, None)) -> dict:
    """Same user model, frames taken from the real video (real embeddings / P(fake)), so the
    full decision applies. Challenges without look_down (the video has no look down).
    cap = (lo, hi): each move's peak angle is drawn from [lo, hi] deg (None = the full,
    very large turns of the video, +-80 deg)."""
    n = n_capture_frames(cfg)
    chs = [c for c in all_challenges(cfg.challenge_steps) if "look_down" not in c]
    rows = []
    for _ in range(trials):
        steps = chs[rng.integers(len(chs))]
        onsets = [cfg.challenge_hold_frontal_s + k * cfg.challenge_step_seconds + rng.uniform(0.3, 0.8)
                  for k in range(len(steps))]
        ts = _timestamps(cfg, rng, n)
        plan = [(t0, d, m, 1.0, 1.0) for t0, d, m, _, _ in _move_plan(rng, steps, onsets)]
        pr = dict(prof)
        if cap[0] is not None:
            for m in steps:
                c = rng.uniform(*cap) if m != "look_up" else rng.uniform(20, 45)
                pr[m] = (prof[m][0], prof[m][1], _capped_src(cache, m, c))
        _, _, src = _sample(pr, base_p, plan, [t / 1000 for t in ts], rng)
        rows.append(_eval(assemble(cache, src), template, steps, ts, cfg))
    out = _rates(rows)
    out["decisions"] = dict(Counter(r["decision"] for r in rows))
    out["challenges"] = len(chs)
    return out


def sweep_replay(prof, base_p, cfg, rng, trials) -> dict:
    """A recording of all four moves in a random order at a natural pace (0.5-1.5 s apart),
    played against a random challenge from a random start offset (0-3 s late)."""
    from app.ml.liveness import LivenessConfig, evaluate_liveness
    lc = LivenessConfig.from_settings(cfg)
    n = n_capture_frames(cfg)
    chs = all_challenges(cfg.challenge_steps)
    moves_all = ["turn_left", "turn_right", "look_up", "look_down"]
    ok = 0
    for _ in range(trials):
        steps = chs[rng.integers(len(chs))]
        order = list(rng.permutation(moves_all))
        t = rng.uniform(0.5, 1.5) + rng.uniform(0.0, 3.0)
        plan = _move_plan(rng, order, [0] * 4)
        fixed = []
        for (_, dur, m, ys, ps) in plan:
            fixed.append((t, dur, m, ys, ps))
            t += dur + rng.uniform(0.5, 1.5)
        ts = _timestamps(cfg, rng, n)
        y, p, _ = _sample(prof, base_p, fixed, [x / 1000 for x in ts], rng)
        ok += evaluate_liveness(steps, y, p, 8.0, ts, lc).passed
    return {"n": trials, "live": ok, "live_rate": round(ok / trials, 4)}


def lfw_replay(lfw_poses: dict, cfg):
    """The simulated L2 recordings (LFW photos ordered frontal, left, frontal, right,
    frontal; one per person) at the pose level: liveness against every challenge, and
    against the matching challenges (starting left -> right) when playback starts late."""
    from app.ml.liveness import LivenessConfig, evaluate_liveness
    if not lfw_poses:
        return "-", {}
    lc = LivenessConfig.from_settings(cfg)
    iv = cfg.challenge_capture_interval_ms
    live = []
    delays = {}
    for poses in lfw_poses.values():
        y, p = [a for a, _ in poses], [b for _, b in poses]
        ts = [i * iv for i in range(len(y))]
        live += [evaluate_liveness(c, y, p, 48.0, ts, lc).passed for c in all_challenges(cfg.challenge_steps)]
    for dly in range(9):
        ok = []
        for poses in lfw_poses.values():
            y = [poses[0][0]] * dly + [a for a, _ in poses]
            p = [poses[0][1]] * dly + [b for _, b in poses]
            ts = [i * iv for i in range(len(y))]
            ok += [evaluate_liveness(c, y, p, 48.0, ts, lc).passed
                   for c in all_challenges(cfg.challenge_steps) if c[:2] == ("turn_left", "turn_right")]
        delays[dly * iv] = f"{sum(ok)}/{len(ok)}"
    return f"{sum(live)}/{len(live)}", delays


def compare_only(args) -> int:
    from app.ml.pipeline import load_pipeline
    prev = REPORT_DIR / "attack_sim.json"
    lfw_poses = {}
    if prev.exists():
        rec = json.loads(prev.read_text()).get("l2_recordings", {})
        lfw_poses = {k: [(x["yaw"], x["pitch"]) for x in v] for k, v in rec.items()}
    print("loading pipeline ...", flush=True)
    pipe = load_pipeline()
    comparison = run_comparison(pipe, lfw_poses, args.seed, args.genuine_trials)
    out = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": args.seed,
           "lfw_recordings_from": str(prev.relative_to(C.ROOT)) if lfw_poses else None,
           "comparison": comparison}
    jp, mp = REPORT_DIR / f"{args.out}.json", REPORT_DIR / f"{args.out}.md"
    jp.write_text(json.dumps(out, indent=2, default=str))
    md = (f"# Liveness hardening: challenge design comparison\n\nGenerated {out['created_at']} by "
          f"`cd backend && uv run python ../scripts/attack_sim.py --compare-only --out {args.out}` "
          f"(seed {args.seed}). LFW replay recordings: poses from {out['lfw_recordings_from']}.\n\n")
    md += render_comparison_md(comparison) if comparison else "video missing; nothing to compare\n"
    mp.write_text(md)
    print(md)
    print(f"wrote {jp} and {mp}")
    return 0


def run_comparison(pipe, lfw_poses, seed, trials) -> dict | None:
    if not VIDEO.exists():
        print(f"compare: {VIDEO} missing; skipped", flush=True)
        return None
    t0 = time.time()
    template = video_template()
    cache = analyze_video(pipe)
    print(f"compare: video {len(cache)} frames analysed in {time.time() - t0:.0f}s", flush=True)
    prof, base_p = move_profiles(cache)
    out = {"video_frames": len(cache), "video_step_ms": VIDEO_STEP_MS,
           "video_yaw": [None if not fa.has_face else round(fa.yaw, 1) for fa, _, _ in cache],
           "video_pitch": [None if not fa.has_face else round(fa.pitch, 1) for fa, _, _ in cache],
           "video_similarity": [None if not fa.has_face or template is None else
                                round(float(np.dot(fa.embedding, template)), 3) for fa, _, _ in cache],
           "video_p_fake": [None if p is None else round(p, 3) for _, _, p in cache],
           "segments": SEGMENTS, "genuine_trials": trials, "designs": {}}
    for name, over in DESIGNS:
        cfg = design_cfg(over)
        rng = np.random.default_rng(seed)
        d = {"settings": over, "n_challenges": len(all_challenges(cfg.challenge_steps)),
             "capture_frames": n_capture_frames(cfg),
             "capture_s": cfg.challenge_hold_frontal_s + cfg.challenge_steps * cfg.challenge_step_seconds}
        d["l2_video"] = video_replay(cache, template, cfg) if template is not None else None
        # LFW recordings (left -> right): exhaustive and delayed playback, pose level
        d["l2_lfw_exhaustive"], d["l2_lfw_delay"] = lfw_replay(lfw_poses, cfg)
        d["l2_sweep"] = sweep_replay(prof, base_p, cfg, rng, trials)
        d["genuine"] = genuine_pose(prof, base_p, cfg, rng, trials)
        d["genuine_slow"] = genuine_pose(prof, base_p, cfg, rng, trials, react=(0.8, 1.5))
        d["genuine_by_reaction"] = {
            f"{r:.1f}": genuine_pose(prof, base_p, cfg, rng, max(200, trials // 5), react=(r, r))["live_rate"]
            for r in (0.2, 0.5, 0.8, 1.1, 1.4, 1.7, 2.0, 2.5, 3.0, 3.5)}
        gv_n = max(100, trials // 10)
        d["genuine_video"] = genuine_video(cache, prof, base_p, template, cfg, rng, gv_n) \
            if template is not None else None
        d["genuine_video_moderate"] = genuine_video(cache, prof, base_p, template, cfg, rng, gv_n,
                                                    cap=(30, 55)) if template is not None else None
        out["designs"][name] = d
        gv = d["genuine_video"]
        print(f"compare [{name}]: video replay live {d['l2_video']['live']}/{d['l2_video']['n']} "
              f"accept {d['l2_video']['accept']}; sweep {d['l2_sweep']['live_rate']}; "
              f"genuine {d['genuine']['live_rate']} slow {d['genuine_slow']['live_rate']}; "
              f"genuine-video accept {gv and gv['accept_rate']} "
              f"(moderate turns {d['genuine_video_moderate'] and d['genuine_video_moderate']['accept_rate']})",
              flush=True)
    return out


def render_comparison_md(c: dict) -> str:
    D = c["designs"]
    names = list(D)
    L = [
        "## Liveness design comparison",
        "",
        f"Same attacks and simulated users under each challenge design (evaluate_login with the "
        f"settings overridden). Cody's video: {c['video_frames']} frames every {c['video_step_ms']} ms. "
        f"Pose-level rows: {c['genuine_trials']} trials each. `live` = liveness passed; `accept` = full decision ACCEPT.",
        "",
        "| | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]

    def row(label, f):
        L.append(f"| {label} | " + " | ".join(f(D[n]) for n in names) + " |")

    def pct(x):
        return "-" if x is None else f"{100 * x:.1f}%"

    row("possible orderings", lambda d: str(d["n_challenges"]))
    row("capture (s) / frames", lambda d: f"{d['capture_s']:.1f} / {d['capture_frames']}")
    row("**L2-video** live (all offsets x challenges)", lambda d: f"{d['l2_video']['live']}/{d['l2_video']['n']} ({pct(d['l2_video']['live_rate'])})")
    row("**L2-video** ACCEPT", lambda d: f"{d['l2_video']['accept']}/{d['l2_video']['n']} ({pct(d['l2_video']['accept_rate'])})")
    row("L2-sweep (4-move recording) live", lambda d: pct(d["l2_sweep"]["live_rate"]))
    row("L2 LFW recordings vs every challenge, live", lambda d: d["l2_lfw_exhaustive"])
    row("L2 LFW recordings vs matching challenges, 1200 ms late, live", lambda d: d["l2_lfw_delay"].get(1200, "-"))
    row("**genuine** (react 0.3-0.8 s) live", lambda d: pct(d["genuine"]["live_rate"]))
    row("genuine, slow (react 0.8-1.5 s) live", lambda d: pct(d["genuine_slow"]["live_rate"]))
    row("genuine-video ACCEPT, full +-80 deg turns (real frames, no look_down)", lambda d: "-" if not d["genuine_video"] else f"{pct(d['genuine_video']['accept_rate'])} ({d['genuine_video']['accept']}/{d['genuine_video']['n']})")
    row("genuine-video ACCEPT, 30-55 deg turns", lambda d: "-" if not d["genuine_video_moderate"] else f"{pct(d['genuine_video_moderate']['accept_rate'])} ({d['genuine_video_moderate']['accept']}/{d['genuine_video_moderate']['n']})")
    L += ["", "Genuine liveness pass rate by fixed reaction delay (s):", "",
          "| design | " + " | ".join(next(iter(D.values()))["genuine_by_reaction"]) + " |",
          "|---|" + "---|" * len(next(iter(D.values()))["genuine_by_reaction"])]
    for n in names:
        L.append(f"| {n} | " + " | ".join(pct(v) for v in D[n]["genuine_by_reaction"].values()) + " |")
    L += ["", "L2 LFW recordings, matching challenges (starting left->right), pass by start delay (ms):", "",
          "| design | " + " | ".join(str(k) for k in next(iter(D.values()))["l2_lfw_delay"]) + " |",
          "|---|" + "---|" * len(next(iter(D.values()))["l2_lfw_delay"])]
    for n in names:
        L.append(f"| {n} | " + " | ".join(D[n]["l2_lfw_delay"].values()) + " |")
    L += ["", "L2-video decisions and the challenges it passed:", ""]
    for n in names:
        v = D[n]["l2_video"]
        L.append(f"- **{n}** ({v['offsets']} offsets x {v['challenges']} challenges, {v['window_frames']} frames): "
                 f"{v['decisions']}; live by challenge: {v['live_by_challenge'] or 'none'}")
    L += ["", "Genuine failure reasons (react 0.3-0.8 s):", ""]
    for n in names:
        gv, gm = D[n]["genuine_video"], D[n]["genuine_video_moderate"]
        L.append(f"- **{n}**: {D[n]['genuine']['fail_reasons'] or 'none'}; genuine-video decisions: "
                 f"full turns {gv['decisions'] if gv else '-'}, 30-55 deg {gm['decisions'] if gm else '-'}")
    L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    sys.exit(main())
