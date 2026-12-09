"""Pre-demo check for the live FaceGuard presentation.

Usage (from backend/):  uv run python ../scripts/preflight.py      (or `make preflight`)

Checks, in order:
  1. Python version (3.11.x expected)
  2. Model files: InsightFace buffalo_l, fine-tuned ViT detector (WARN if the app will
     fall back to the base model)
  3. SQLite DB present; lists enrolled identities and the attempt count (read-only)
  4. Backend http://localhost:8000/api/health (WARN if not running)
  5. Frontend http://localhost:5173 (WARN if not running)
  6. One warm-up inference through the real pipeline (app.ml.pipeline.load_pipeline) on a
     local face image, with timings. If the backend is up, the same image is also sent to
     POST /api/detect so the *server's* first inference is warm too (nothing is stored).

Prints PASS / WARN / FAIL per check and a summary. Exit code 1 if any check FAILs.
Read-only: never writes to data/ or the DB.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import _common as C  # puts backend/ on sys.path, sets NO_ALBUMENTATIONS_UPDATE

BACKEND = "http://localhost:8000"
FRONTEND = "http://localhost:5173"

results: list[tuple[str, str, str]] = []  # (status, check, detail)


def report(status: str, check: str, detail: str = "") -> None:
    results.append((status, check, detail))
    print(f"[{status:<4}] {check}" + (f": {detail}" if detail else ""), flush=True)


def http_get(url: str, timeout: float = 3.0) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": "faceguard-preflight"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def http_post_file(url: str, path: Path, timeout: float = 120.0) -> tuple[int, bytes]:
    boundary = uuid.uuid4().hex
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
        f"filename=\"{path.name}\"\r\nContent-Type: image/jpeg\r\n\r\n"
    ).encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}",
                 "User-Agent": "faceguard-preflight"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


# ----------------------------------------------------------------------------
def check_python() -> None:
    v = sys.version_info
    s = f"{v.major}.{v.minor}.{v.micro}"
    if (v.major, v.minor) == (3, 11):
        report("PASS", "Python version", s)
    elif (v.major, v.minor) >= (3, 10):
        report("WARN", "Python version", f"{s} (project is pinned to 3.11)")
    else:
        report("FAIL", "Python version", f"{s} (need 3.11; run from backend/ with `uv run`)")


def check_models() -> None:
    from app import config

    buffalo = config.MODEL_DIR / "models" / "buffalo_l"
    onnx = sorted(p.name for p in buffalo.glob("*.onnx")) if buffalo.is_dir() else []
    needed = {"det_10g.onnx", "w600k_r50.onnx", "1k3d68.onnx"}  # SCRFD, ArcFace, head pose
    missing = needed - set(onnx)
    if not missing:
        report("PASS", "InsightFace buffalo_l", f"{buffalo} ({len(onnx)} onnx files)")
    else:
        report("FAIL", "InsightFace buffalo_l",
               f"missing {sorted(missing)} in {buffalo}; start the backend once with network "
               "to download buffalo_l.zip")

    ft = config.FINETUNED_DETECTOR
    if (ft / "config.json").exists() and (ft / "model.safetensors").exists():
        report("PASS", "Fine-tuned detector", f"{ft} (T_FAKE {config.settings.t_fake})")
    else:
        report("WARN", "Fine-tuned detector",
               f"not found at {ft}; app falls back to {config.BASE_DETECTOR} with T_FAKE "
               f"{config.settings.t_fake} (near chance on DeepFakeFace; rebuild with "
               "`make train-detector` or copy the folder over)")
    print(f"       detector in use: {config.settings.detector_model_id}")


def check_db() -> None:
    from app import config

    db = config.DB_PATH
    if not db.exists():
        report("FAIL", "Database", f"{db} not found (enroll once or copy faceguard.db)")
        return
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        rows = con.execute(
            "SELECT i.id, i.name, COUNT(e.id) FROM identities i "
            "LEFT JOIN embeddings e ON e.identity_id = i.id GROUP BY i.id ORDER BY i.id"
        ).fetchall()
        try:
            n_att = con.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]
        except sqlite3.OperationalError:
            n_att = 0
        con.close()
    except sqlite3.Error as e:
        report("FAIL", "Database", f"{db}: {e}")
        return
    report("PASS", "Database", f"{db}: {len(rows)} identities, {n_att} logged attempts")
    for iid, name, n in rows:
        print(f"       #{iid:<3} {name}  ({n} embeddings)")
    print("       Reminder: delete last rehearsal's volunteer on the Identities tab "
          "(enrolling a duplicate name fails).")


def check_backend() -> bool:
    try:
        status, body = http_get(f"{BACKEND}/api/health")
        h = json.loads(body)
    except (urllib.error.URLError, OSError, ValueError) as e:
        report("WARN", "Backend :8000", f"not reachable ({getattr(e, 'reason', e)}); start with `make backend`")
        return False
    if status == 200 and h.get("models_loaded"):
        det = str(h.get("detector", ""))
        if det == "fake-detector":
            report("WARN", "Backend :8000", f"running the FAKE pipeline ({det}); restart without "
                   "FACEGUARD_FAKE_PIPELINE")
        else:
            report("PASS", "Backend :8000", f"ok, detector={det}, device={h.get('device')}")
        return True
    report("FAIL", "Backend :8000", f"health returned {status}: {h}")
    return False


def check_frontend() -> None:
    try:
        status, _ = http_get(FRONTEND)
    except (urllib.error.URLError, OSError) as e:
        report("WARN", "Frontend :5173", f"not reachable ({getattr(e, 'reason', e)}); start with `make frontend`")
        return
    if status == 200:
        report("PASS", "Frontend :5173", f"ok, open {FRONTEND} in Chrome")
    else:
        report("WARN", "Frontend :5173", f"HTTP {status}")


def find_warmup_image(explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    candidates: list[Path] = []
    lfw = C.LFW_DIR / "George_W_Bush"
    candidates += sorted(lfw.glob("*.jpg"))[:1]
    if C.LFW_DIR.is_dir():
        candidates += sorted(C.LFW_DIR.glob("*/*.jpg"))[:1]
    candidates += sorted((C.FAKES_DIR / "real").glob("*.jpg"))[:1]
    candidates += sorted((C.DATA_DIR / "user_photos").glob("*.jpg"))[:1]
    return candidates[0] if candidates else None


def warmup(image: Path | None, backend_up: bool) -> None:
    if image is None:
        report("WARN", "Warm-up inference", "no local face image found (data/lfw, data/fakes/real, "
               "data/user_photos); pass --image PATH")
        return
    from app.ml.interfaces import NoFaceError
    from app.ml.pipeline import load_pipeline

    print(f"       warm-up image: {image}")
    t0 = time.perf_counter()
    try:
        pipe = load_pipeline()
    except Exception as e:  # noqa: BLE001 - report any load failure
        report("FAIL", "Load pipeline", f"{type(e).__name__}: {e}")
        return
    t_load = time.perf_counter() - t0
    report("PASS", "Load pipeline", f"{t_load:.1f} s ({pipe.device})")

    data = image.read_bytes()
    runs = []
    for k in range(2):
        t0 = time.perf_counter()
        try:
            fa = pipe.analyze(data)
        except NoFaceError as e:
            report("FAIL", "Warm-up inference", f"no face found in {image.name}: {e}; pass --image")
            return
        runs.append((time.perf_counter() - t0, fa))
    (t_cold, _), (t_warm, fa) = runs
    tm = fa.timings_ms
    report("PASS", "Warm-up inference",
           f"cold {t_cold * 1000:.0f} ms, warm {t_warm * 1000:.0f} ms "
           f"(warm: detect {tm.get('detect')} / embed {tm.get('embed')} / ViT {tm.get('fake')} ms), "
           f"P(fake)={fa.fake_probability:.3f}")

    # One 8-frame sequence: exercises the thread pool + head-pose model the login path uses.
    t0 = time.perf_counter()
    seq = pipe.analyze_sequence([data] * 8)
    f0 = seq.frames[0]
    pose = f"yaw={f0.yaw:.1f} pitch={f0.pitch:.1f}" if f0.has_face else "no face"
    report("PASS", "Warm-up login path",
           f"8 frames in {(time.perf_counter() - t0) * 1000:.0f} ms, {pose}")

    if backend_up:
        t0 = time.perf_counter()
        try:
            status, body = http_post_file(f"{BACKEND}/api/detect", image)
            d = json.loads(body)
            report("PASS" if status == 200 else "WARN", "Backend warm-up (/api/detect)",
                   f"{(time.perf_counter() - t0) * 1000:.0f} ms, P(fake)={d.get('fake_probability')}")
        except (urllib.error.URLError, OSError, ValueError) as e:
            report("WARN", "Backend warm-up (/api/detect)", str(getattr(e, "reason", e)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", help="face image for the warm-up inference")
    ap.add_argument("--skip-warmup", action="store_true", help="skip loading the models")
    args = ap.parse_args()

    print("== FaceGuard preflight ==")
    check_python()
    check_models()
    check_db()
    backend_up = check_backend()
    check_frontend()
    if not args.skip_warmup:
        warmup(find_warmup_image(args.image), backend_up)

    n = {s: sum(1 for r in results if r[0] == s) for s in ("PASS", "WARN", "FAIL")}
    print("\n== summary ==")
    for status, check, detail in results:
        if status != "PASS":
            print(f"  {status}: {check}: {detail}")
    verdict = "FAIL" if n["FAIL"] else ("PASS with warnings" if n["WARN"] else "PASS")
    print(f"  {n['PASS']} pass, {n['WARN']} warn, {n['FAIL']} fail -> {verdict}")
    return 1 if n["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
