"""Make a deepfake of a person enrolled on the spot, for the live demo.

Usage (from backend/):  uv run python ../scripts/volunteer_deepfake.py --name "Maya R."
                        (or `make volunteer-fake NAME="Maya R."`)

What it does:
  1. Source face: the most frontal frame of the person's latest ACCEPTed login
     (data/attempts/<id>/, saved by the app), or --photo PATH.
  2. Swaps that face onto --n LFW photos of people who are not enrolled (InsightFace
     inswapper_128, the same swapper as scripts/deepfake_attack.py), seeded.
  3. Scores every fake with the real pipeline (FaceGuardPipeline.verify: ArcFace + ViT +
     swap head if enabled) against the person's enrolled template, exactly like /verify.
  4. Writes data/volunteer_fake/<name>/fake_XX.jpg and copies the most clearly flagged fake
     to DEMO_fake.jpg, then prints the honest count (how many of the n were caught).

Upload DEMO_fake.jpg on the Verify tab with the volunteer as the claimed identity: the
similarity shows it IS a convincing fake of them, and the fake check rejects it.
All output is under data/ (gitignored); nothing biometric goes into git.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import _common as C
import cv2

from deepfake_attack import insight_face, jpg, load_swapper, load_template, read, swap  # noqa: E402

OUT_ROOT = C.DATA_DIR / "volunteer_fake"


def find_identity(db: Path, name: str | None) -> tuple[int, str]:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        if name:
            row = conn.execute("SELECT id, name FROM identities WHERE name = ?", (name,)).fetchone()
            if not row:
                names = [r[0] for r in conn.execute("SELECT name FROM identities ORDER BY id")]
                raise SystemExit(f"no identity named {name!r}. Enrolled: {', '.join(names)}")
        else:
            row = conn.execute("SELECT id, name FROM identities ORDER BY id DESC LIMIT 1").fetchone()
            if not row:
                raise SystemExit("no identities enrolled")
        return int(row[0]), str(row[1])
    finally:
        conn.close()


def latest_login_frames(db: Path, identity_id: int) -> list[Path]:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT id, frames_dir FROM attempts WHERE identity_id = ? AND decision = 'ACCEPT' "
            "ORDER BY id DESC", (identity_id,)).fetchall()
    finally:
        conn.close()
    for attempt_id, frames_dir in rows:
        d = Path(frames_dir) if frames_dir else C.DATA_DIR / "attempts" / str(attempt_id)
        if not d.is_absolute():
            d = C.ROOT / d
        frames = sorted(d.glob("frame*.jpg"))
        if frames:
            return frames
    return []


def most_frontal_frame(pipe, frames: list[Path]):
    """(path, image) of the frame whose face is closest to frontal, using the app's own pose."""
    best = None
    for p in frames:
        fa = pipe._analyze_frame(0, p.read_bytes())[0]
        if not fa.has_face or fa.yaw is None:
            continue
        score = fa.yaw ** 2 + (fa.pitch or 0.0) ** 2
        if best is None or score < best[0]:
            best = (score, p)
    if best is None:
        raise SystemExit("no frame with a face in the latest accepted login; pass --photo")
    return best[1], read(best[1])


def lfw_targets(enrolled: list[str], n: int, seed: int) -> list[Path]:
    skip = {e.replace(" ", "_") for e in enrolled}
    people = sorted(d for d in C.LFW_DIR.iterdir() if d.is_dir() and d.name not in skip)
    rng = random.Random(seed)
    rng.shuffle(people)
    return [sorted(d.glob("*.jpg"))[0] for d in people[: n * 3] if any(d.glob("*.jpg"))]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", help="enrolled name (default: the newest identity)")
    ap.add_argument("--photo", type=Path, help="source photo of the person (default: their latest login)")
    ap.add_argument("--n", type=int, default=8, help="number of fakes to make")
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--no-open", action="store_true", help="don't open the folder in Finder")
    args = ap.parse_args()

    from app.config import settings
    from app.ml.interfaces import NoFaceError
    from app.ml.pipeline import load_pipeline
    from app.ml.preprocess import INSIGHTFACE_PROVIDERS

    t0 = time.time()
    db = C.DATA_DIR / "faceguard.db"
    identity_id, name = find_identity(db, args.name)
    _, template, n_emb, enrolled = load_template(db, identity_id)
    print(f"target: #{identity_id} {name} ({n_emb} enrolment embeddings)", flush=True)

    print("loading models ...", flush=True)
    pipe = load_pipeline()
    swapper, _ = load_swapper(INSIGHTFACE_PROVIDERS)
    print(f"detector: {pipe.detector_name}", flush=True)

    if args.photo:
        src_path, src_img = args.photo, read(args.photo)
    else:
        frames = latest_login_frames(db, identity_id)
        if not frames:
            raise SystemExit(f"{name} has no accepted login with saved frames yet; log in once, or pass --photo")
        src_path, src_img = most_frontal_frame(pipe, frames)
    try:
        src = insight_face(pipe.preprocessor, src_img, with_embedding=True)
    except NoFaceError:
        raise SystemExit(f"no face found in the source {src_path}")
    print(f"source face: {src_path}", flush=True)

    slug = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") or f"id{identity_id}"
    out = OUT_ROOT / slug
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    rows = []
    for tgt in lfw_targets(enrolled, args.n, args.seed):
        if len(rows) >= args.n:
            break
        fake = swap(pipe.preprocessor, swapper, src, read(tgt))
        if fake is None:
            continue
        r = pipe.verify(jpg(fake), template)
        k = len(rows) + 1
        path = out / f"fake_{k:02d}.jpg"
        cv2.imwrite(str(path), fake, [cv2.IMWRITE_JPEG_QUALITY, 90])
        rows.append({"file": path.name, "onto": tgt.parent.name, "decision": r.decision.value,
                     "similarity": r.similarity, "fake_probability": r.fake_probability})

    print(f"\n{'file':<12}{'swapped onto':<28}{'similarity':>11}{'P(fake)':>9}  decision")
    for r in rows:
        sim = "n/a" if r["similarity"] is None else f"{r['similarity']:.3f}"
        pf = "n/a" if r["fake_probability"] is None else f"{r['fake_probability']:.3f}"
        print(f"{r['file']:<12}{r['onto'][:26]:<28}{sim:>11}{pf:>9}  {r['decision']}")

    looks_like = [r for r in rows if r["similarity"] is not None and r["similarity"] >= settings.t_sim]
    caught = [r for r in rows if r["decision"] == "REJECT_FAKE"]
    accepted = [r for r in rows if r["decision"] == "ACCEPT"]
    print(f"\n{len(looks_like)}/{len(rows)} fakes match {name} (similarity >= {settings.t_sim}); "
          f"{len(caught)}/{len(rows)} rejected as fake; {len(accepted)}/{len(rows)} accepted.")

    (out / "results.json").write_text(json.dumps({"identity_id": identity_id, "name": name,
                                                   "source": str(src_path), "detector": pipe.detector_name,
                                                   "rows": rows}, indent=2))
    if caught:
        demo = max(caught, key=lambda r: r["fake_probability"] or 0.0)
        shutil.copy(out / demo["file"], out / "DEMO_fake.jpg")
        print(f"DEMO_fake.jpg = {demo['file']} (similarity {demo['similarity']:.3f}, "
              f"P(fake) {demo['fake_probability']:.3f})")
    else:
        print("None were caught: show one anyway and say so (it is the known weakness).")
    print(f"folder: {out}  ({time.time() - t0:.0f} s)")
    if not args.no_open and sys.platform == "darwin":
        subprocess.run(["open", str(out)], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
