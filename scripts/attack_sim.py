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
per-challenge outcome of each recording (all 10 possible challenges).

Usage (from backend/):
    uv run python ../scripts/attack_sim.py               # 20 trials per scenario
    uv run python ../scripts/attack_sim.py --trials 40 --people 5
Outputs: report/attack_sim.json, report/attack_sim.md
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
from app.ml.liveness import CHALLENGE_PAIRS, random_steps  # noqa: E402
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


def evaluate_frames(pipe, template, steps, frames, label, extra=None, seq=None) -> dict:
    if seq is None:
        seq = pipe.analyze_sequence(frames, settings.login_fake_frames)
    ts = [i * settings.challenge_capture_interval_ms for i in range(len(seq.frames))]
    ev = evaluate_login(seq, template, steps, ts, settings)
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
    args = ap.parse_args()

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
    # the one challenge the recordings match (left->right), at every start delay
    delay_live = {}
    for d in range(0, 9):
        ok = []
        for name, (frames, seq) in recordings.items():
            padded = _replace(seq, frames=[seq.frames[0]] * d + list(seq.frames),
                              fake_frames=[j + d for j in seq.fake_frames])
            r = evaluate_frames(pipe, templates[name], ("turn_left", "turn_right"),
                                [frames[0]] * d + frames, "L2-delay", seq=padded)
            ok.append(r["liveness_passed"])
        delay_live[d * settings.challenge_capture_interval_ms] = f"{sum(ok)}/{len(ok)}"
    print("L2 left->right liveness pass by start delay (ms):", delay_live, flush=True)
    results_delay = delay_live

    # exhaustive: every possible challenge against every recording
    per_challenge = {}
    for steps in CHALLENGE_PAIRS:
        key = "->".join(steps)
        per_challenge[key] = {}
        for name, (frames, seq) in recordings.items():
            r = evaluate_frames(pipe, templates[name], steps, frames, "L2-replay", seq=seq)
            per_challenge[key][name] = {"decision": r["decision"], "liveness": r["liveness_passed"]}
    l2_live = [v["liveness"] for d in per_challenge.values() for v in d.values()]
    l2_exhaustive_rate = round(sum(l2_live) / len(l2_live), 3) if l2_live else None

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
        "trials": results,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "attack_sim.json").write_text(json.dumps(out, indent=2, default=str))
    md = render_md(out)
    (REPORT_DIR / "attack_sim.md").write_text(md)
    print()
    print(md)
    print(f"wrote {REPORT_DIR / 'attack_sim.json'} and {REPORT_DIR / 'attack_sim.md'}")
    return 0


def render_md(o: dict) -> str:
    th = o["thresholds"]
    L = [
        "# Attack simulation: login liveness challenge",
        "",
        f"Generated {o['created_at']} by `make attack-sim` (scripts/attack_sim.py). "
        f"People: {', '.join(o['people'])}. {o['trials_per_scenario']} trials per scenario, seed {o['seed']}.",
        f"Thresholds: t_sim {th['t_sim']}, t_fake {th['t_fake']}, yaw {th['yaw_deg']} deg, "
        f"pitch {th['pitch_deg']} deg, frontal {th['frontal_deg']} deg, min motion {th['min_motion']}.",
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
        "## L2 replay: start delay vs the matching challenge (turn_left -> turn_right)",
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
        f"(1 of the {len(o['l2_per_challenge'])} possible challenges = 0.1 is the design expectation for "
        "a recording with one left->right turn).",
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


if __name__ == "__main__":
    sys.exit(main())
