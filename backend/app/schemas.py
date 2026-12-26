"""API contract. FROZEN: frontend/src/api.ts mirrors these types exactly."""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel


class Decision(str, Enum):
    ACCEPT = "ACCEPT"
    REJECT_FAKE = "REJECT_FAKE"
    REJECT_MISMATCH = "REJECT_MISMATCH"
    NO_FACE = "NO_FACE"
    REJECT_LIVENESS = "REJECT_LIVENESS"  # login only: challenge not completed


class FaceBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    score: float


class Thresholds(BaseModel):
    t_sim: float
    t_fake: float


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    device: str
    verifier: str
    detector: str


class RejectedImage(BaseModel):
    index: int
    reason: str


class EnrollResponse(BaseModel):
    identity_id: int
    name: str
    images_used: int
    rejected: list[RejectedImage]


class Identity(BaseModel):
    identity_id: int
    name: str
    images_used: int
    created_at: datetime


class VerifyResponse(BaseModel):
    decision: Decision
    similarity: float | None
    fake_probability: float | None
    thresholds: Thresholds
    face_box: FaceBox | None
    warnings: list[str]
    timings_ms: dict[str, float]


class DetectResponse(BaseModel):
    fake_probability: float | None
    label: str | None
    face_box: FaceBox | None
    warnings: list[str]


# ---------------------------------------------------------------- Login + liveness
# Login = POST /api/login/challenge (Form identity_id) -> ChallengeResponse, then the client
# films the user following `steps` and sends POST /api/login (multipart: challenge_id,
# identity_id, frames[] JPEGs in capture order, timestamps_ms = JSON list of capture times
# relative to the first frame, attack_label) -> LoginResponse.
# On ACCEPT, `session_token` is returned; GET /api/me and POST /api/logout take it as
# "Authorization: Bearer <token>". GET /api/attempts?limit=N lists logged attempts.

ChallengeStep = Literal["turn_left", "turn_right", "look_up", "look_down"]
# Labels for attack testing. "turn_left" means the user turns their head to THEIR left.
AttackLabel = Literal["unlabeled", "genuine", "l1_print", "l1_screen", "l2_replay", "other"]


class ChallengeResponse(BaseModel):
    challenge_id: str
    identity_id: int
    name: str
    steps: list[ChallengeStep]          # random, in the order they must be performed
    hold_frontal_s: float               # look straight at the camera this long first
    step_seconds: float                 # time allotted to each step
    capture_interval_ms: int            # suggested frame interval
    max_frames: int
    expires_in: float                   # seconds until the challenge is void (single use)


class LivenessStep(BaseModel):
    step: ChallengeStep
    passed: bool
    frame_index: int | None             # first frame (in order) where the step was reached
    peak_deg: float | None              # most extreme angle seen in the step's direction


class LivenessResult(BaseModel):
    passed: bool
    reason: str | None                  # why it failed, None when passed
    started_frontal: bool
    steps: list[LivenessStep]
    yaw: list[float | None]             # per received frame, degrees; + = user's left; None = no face
    pitch: list[float | None]           # per received frame, degrees; + = looking up; None = no face
    frame_motion: float | None          # mean abs pixel change between consecutive face crops (0-255)
    yaw_threshold_deg: float
    pitch_threshold_deg: float


class LoginResponse(BaseModel):
    decision: Decision
    attempt_id: int
    identity_id: int
    name: str
    similarity: float | None            # mean cosine over frames with a face
    similarity_min: float | None        # worst frame: every frame must be the claimed person
    fake_probability: float | None      # max P(fake) over the frontal frames checked
    liveness: LivenessResult
    thresholds: Thresholds
    frames_received: int
    frames_with_face: int
    best_frame_index: int | None        # most frontal frame, used for the face box / thumbnail
    face_box: FaceBox | None            # on best_frame_index
    session_token: str | None           # set only on ACCEPT
    warnings: list[str]
    timings_ms: dict[str, float]
    timestamps_ms: list[float]          # server arrival time of each frame, from the first


class SessionInfo(BaseModel):
    identity_id: int
    name: str
    logged_in_at: datetime
    attempt_id: int
    similarity: float | None
    fake_probability: float | None


class AttemptRecord(BaseModel):
    attempt_id: int
    created_at: datetime
    identity_id: int | None
    name: str | None
    attack_label: AttackLabel
    decision: Decision
    similarity: float | None
    similarity_min: float | None
    fake_probability: float | None
    liveness_passed: bool
    liveness_reason: str | None
    frames_received: int
