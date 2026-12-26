"""Central configuration. Thresholds are config, never hard-coded elsewhere."""
from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]  # repo root
DATA_DIR = Path(os.getenv("FACEGUARD_DATA_DIR", ROOT / "data"))
DB_PATH = Path(os.getenv("FACEGUARD_DB", DATA_DIR / "faceguard.db"))
MODEL_DIR = Path(os.getenv("FACEGUARD_MODEL_DIR", DATA_DIR / "models"))


BASE_DETECTOR = "prithivMLmods/Deep-Fake-Detector-v2-Model"
# Fine-tuned on DeepFakeFace by scripts/train_detector.py (--degrade strong). Not in git;
# rebuild with `make train-detector`. Falls back to the base model if absent.
FINETUNED_DETECTOR = MODEL_DIR / "detector-dff-ft-lowres"
_HAVE_FT = (FINETUNED_DETECTOR / "config.json").exists()


def _off_if_negative(v: float) -> float | None:
    return v if v >= 0 else None


class Settings(BaseModel):
    # Decision thresholds. T_FAKE for the fine-tuned detector is calibrated on held-out LFW
    # real photos to ~5% false positives (scripts/train_detector.py calibrate); the base
    # model is uncalibrated, so it keeps 0.5.
    t_sim: float = float(os.getenv("FACEGUARD_T_SIM", 0.35))
    t_fake: float = float(os.getenv("FACEGUARD_T_FAKE", 0.90 if _HAVE_FT else 0.5))

    # Models
    insightface_pack: str = "buffalo_l"
    det_size: int = 640
    detector_model_id: str = os.getenv(
        "FACEGUARD_DETECTOR", str(FINETUNED_DETECTOR) if _HAVE_FT else BASE_DETECTOR
    )
    detector_fallback_id: str = "dima806/deepfake_vs_real_image_detection"

    # Preprocessing
    min_face_px: int = 60
    fake_crop_margin: float = 0.30
    fake_input_size: int = 224
    enroll_min_images: int = 1  # API accepts 1+, UI asks for 3-5
    enroll_max_images: int = 10

    # ---- Login + liveness (app/ml/liveness.py, app/ml/login.py, app/api/login.py)
    # Head-pose thresholds, degrees. yaw + = user's left, pitch + = looking up.
    liveness_yaw_deg: float = float(os.getenv("FACEGUARD_LIVENESS_YAW_DEG", 20.0))
    liveness_pitch_deg: float = float(os.getenv("FACEGUARD_LIVENESS_PITCH_DEG", 15.0))
    liveness_frontal_deg: float = float(os.getenv("FACEGUARD_LIVENESS_FRONTAL_DEG", 12.0))
    liveness_frontal_frames: int = int(os.getenv("FACEGUARD_LIVENESS_FRONTAL_FRAMES", 3))
    # Mean abs grey-level change (0-255) between consecutive aligned 112x112 face crops;
    # below this the sequence is treated as a static photo.
    liveness_min_motion: float = float(os.getenv("FACEGUARD_LIVENESS_MIN_MOTION", 1.5))
    # Each step must happen while its prompt is shown (+/- these margins, seconds).
    liveness_window_early_s: float = float(os.getenv("FACEGUARD_LIVENESS_WINDOW_EARLY_S", 0.3))
    liveness_window_late_s: float = float(os.getenv("FACEGUARD_LIVENESS_WINDOW_LATE_S", 0.8))
    # A look_up/look_down step only counts on a frame with |yaw| <= this (degrees): at
    # extreme yaw the pose estimate reports a spurious pitch, so a head turn would otherwise
    # also pass "look up". Negative = off.
    liveness_pitch_max_yaw_deg: float | None = _off_if_negative(
        float(os.getenv("FACEGUARD_LIVENESS_PITCH_MAX_YAW_DEG", 25.0)))
    # Fewer frames with a face than this fraction of the frames received -> NO_FACE.
    login_min_face_fraction: float = float(os.getenv("FACEGUARD_LOGIN_MIN_FACE_FRACTION", 0.5))
    login_fake_frames: int = int(os.getenv("FACEGUARD_LOGIN_FAKE_FRAMES", 3))  # ViT on N most frontal
    # Face-swap detector (app/ml/swap_detector.py): a trained head on the ViT's features,
    # artifact data/models/swap-head/ (`make train-swap-detector`). ON by default (team
    # decision, Dec 10): it cuts swap-deepfake accepts (report/swap_detector.md), but genuine
    # webcam frames score close to the threshold (sequence P(fake) 0.83-0.89 vs T_FAKE 0.90),
    # so a real user can be rejected as REJECT_FAKE. Set FACEGUARD_SWAP_DETECTOR=0 to turn it
    # off; a missing artifact also means off (the app then behaves exactly as without it).
    swap_detector_enabled: bool = os.getenv("FACEGUARD_SWAP_DETECTOR", "1") == "1"
    # With the swap head loaded, login ALSO scores the N most turned frames (largest |yaw|,
    # pitch as tie-break), where swaps show artefacts. Ignored without the swap head.
    login_fake_turned_frames: int = int(os.getenv("FACEGUARD_LOGIN_FAKE_TURNED_FRAMES", 3))
    login_min_frames: int = 3
    # Steps per challenge: distinct, >= 1 yaw turn, random order (2 -> 10 orderings, 3 -> 24).
    challenge_steps: int = int(os.getenv("FACEGUARD_CHALLENGE_STEPS", 2))
    challenge_ttl_s: float = float(os.getenv("FACEGUARD_CHALLENGE_TTL_S", 30.0))
    challenge_hold_frontal_s: float = float(os.getenv("FACEGUARD_CHALLENGE_HOLD_S", 1.5))
    challenge_step_seconds: float = float(os.getenv("FACEGUARD_CHALLENGE_STEP_S", 3.0))  # time per prompt
    challenge_capture_interval_ms: int = 300
    # The client films hold + steps * step_seconds at capture_interval_ms: 1.5 + 3 x 3 s =
    # 10.5 s -> 35 frames at 300 ms (set MAX_FRAMES=36 for 3 steps). Default 2 steps: 7.5 s -> 25 frames.
    challenge_max_frames: int = int(os.getenv("FACEGUARD_CHALLENGE_MAX_FRAMES", 28))
    # Frames held in memory across all logins in progress.
    login_buffer_bytes: int = int(os.getenv("FACEGUARD_LOGIN_BUFFER_BYTES", 256 * 1024 * 1024))
    session_ttl_s: float = float(os.getenv("FACEGUARD_SESSION_TTL_S", 8 * 3600))

    # ---- Input validation (app/api/uploads.py). Nothing past these limits reaches the models.
    max_upload_bytes: int = int(os.getenv("FACEGUARD_MAX_UPLOAD_BYTES", 8 * 1024 * 1024))  # per file
    # Whole multipart request (Content-Length), checked before the body is parsed.
    max_request_bytes: int = int(os.getenv("FACEGUARD_MAX_REQUEST_BYTES", 100 * 1024 * 1024))
    max_image_side: int = int(os.getenv("FACEGUARD_MAX_IMAGE_SIDE", 4096))  # px, either side
    max_name_len: int = int(os.getenv("FACEGUARD_MAX_NAME_LEN", 64))
    # Declared Content-Type must be one of these. A missing type or application/octet-stream
    # (browsers sometimes omit it) is accepted only if the bytes start with a JPEG/PNG/WEBP
    # magic number. Bytes that claim an allowed type but do not decode are rejected by the
    # pipeline as "invalid image" (400).
    allowed_image_types: tuple[str, ...] = ("image/jpeg", "image/png", "image/webp")


settings = Settings()
