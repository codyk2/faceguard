"""Face login with an active head-pose liveness challenge.

  POST /login/challenge   Form identity_id -> ChallengeResponse (single use, expires)
  POST /login/frame       multipart challenge_id, file -> 204; sent as each frame is captured
  POST /login             Form challenge_id, identity_id, attack_label
                          -> LoginResponse (session_token on ACCEPT)
  GET  /me                Authorization: Bearer <token> -> SessionInfo
  POST /logout            Authorization: Bearer <token> -> 204
  GET  /attempts?limit=N  X-Admin-Token -> list[AttemptRecord], newest first

Frame times are the server's own arrival times, never values sent by the client: a client that
could choose them could claim that any movement happened while its prompt was shown.

Challenges and sessions live in memory (LoginState on app.state): a restart logs
everyone out, which is fine for the prototype. Every login attempt that reaches the
model (valid challenge, valid frame count) is logged to the `attempts` table with its frames.
The decision itself is app.ml.login.evaluate_login (shared with scripts/attack_sim.py).
"""
from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, get_args

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.api.admin import require_admin
from app.api.deps import get_pipeline, get_store
from app.api.uploads import read_image_upload
from app.config import settings
from app.ml.interfaces import Pipeline
from app.ml.liveness import random_steps
from app.ml.login import evaluate_login
from app.schemas import (
    AttackLabel,
    AttemptRecord,
    ChallengeResponse,
    LoginResponse,
    SessionInfo,
    Thresholds,
)
from app.store import Store

router = APIRouter()
ATTACK_LABELS = set(get_args(AttackLabel))


@dataclass
class Challenge:
    challenge_id: str
    identity_id: int
    steps: list[str]
    expires_at: float
    frames: list[bytes] = field(default_factory=list)
    arrived_at: list[float] = field(default_factory=list)  # LoginState.clock(), one per frame

    def timestamps_ms(self) -> list[float]:
        """Arrival times relative to the first frame."""
        return [round((t - self.arrived_at[0]) * 1000.0, 1) for t in self.arrived_at]


@dataclass
class Session:
    info: SessionInfo
    expires_at: float


class LoginState:
    """In-memory challenges and sessions. `clock` is injectable for tests."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self.clock = clock
        self._lock = threading.Lock()
        self.challenges: dict[str, Challenge] = {}
        self.sessions: dict[str, Session] = {}

    def new_challenge(self, identity_id: int) -> Challenge:
        now = self.clock()
        c = Challenge(secrets.token_urlsafe(24), identity_id, random_steps(),
                      now + settings.challenge_ttl_s)
        with self._lock:
            # drop expired ones so the dict cannot grow without bound
            for k in [k for k, v in self.challenges.items() if v.expires_at <= now]:
                del self.challenges[k]
            self.challenges[c.challenge_id] = c
        return c

    def add_frame(self, challenge_id: str, data: bytes) -> None:
        """Store a frame with its arrival time. Any error uses up the challenge."""
        with self._lock:
            now = self.clock()
            c = self.challenges.get(challenge_id)
            if c is None:
                raise HTTPException(400, "unknown or already used challenge")
            error: HTTPException | None = None
            buffered = sum(len(f) for ch in self.challenges.values() for f in ch.frames)
            if now >= c.expires_at:
                error = HTTPException(410, "challenge expired; request a new one")
            elif len(c.frames) >= settings.challenge_max_frames:
                error = HTTPException(400, f"expected at most {settings.challenge_max_frames} frames")
            elif buffered + len(data) > settings.login_buffer_bytes:
                error = HTTPException(503, "too many logins in progress; try again shortly")
            if error is not None:
                del self.challenges[challenge_id]
                raise error
            c.frames.append(data)
            c.arrived_at.append(now)

    def drop_challenge(self, challenge_id: str) -> None:
        with self._lock:
            self.challenges.pop(challenge_id, None)

    def take_challenge(self, challenge_id: str) -> tuple[Challenge | None, bool]:
        """Pop (consume) a challenge. Returns (challenge, expired)."""
        with self._lock:
            c = self.challenges.pop(challenge_id, None)
        if c is None:
            return None, False
        return c, self.clock() >= c.expires_at

    def new_session(self, info: SessionInfo) -> str:
        token = secrets.token_urlsafe(32)
        with self._lock:
            self.sessions[token] = Session(info, self.clock() + settings.session_ttl_s)
        return token

    def get_session(self, token: str) -> SessionInfo | None:
        with self._lock:
            s = self.sessions.get(token)
            if s is None:
                return None
            if self.clock() >= s.expires_at:
                del self.sessions[token]
                return None
            return s.info

    def end_sessions_for(self, identity_id: int) -> None:
        with self._lock:
            for k in [k for k, s in self.sessions.items() if s.info.identity_id == identity_id]:
                del self.sessions[k]

    def end_session(self, token: str) -> bool:
        with self._lock:
            return self.sessions.pop(token, None) is not None


def get_login_state(request: Request) -> LoginState:
    state = getattr(request.app.state, "login", None)
    if state is None:
        state = request.app.state.login = LoginState()
    return state


def _bearer(authorization: str | None) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "missing bearer token", headers={"WWW-Authenticate": "Bearer"})
    token = authorization[7:].strip()
    if not token:
        raise HTTPException(401, "missing bearer token", headers={"WWW-Authenticate": "Bearer"})
    return token


@router.post("/login/challenge", response_model=ChallengeResponse)
async def login_challenge(
    identity_id: int = Form(...),
    store: Store = Depends(get_store),
    state: LoginState = Depends(get_login_state),
) -> ChallengeResponse:
    ident = await run_in_threadpool(store.get_identity, identity_id)
    if ident is None:
        raise HTTPException(404, "identity not found")
    c = state.new_challenge(identity_id)
    return ChallengeResponse(
        challenge_id=c.challenge_id,
        identity_id=identity_id,
        name=ident["name"],
        steps=c.steps,
        hold_frontal_s=settings.challenge_hold_frontal_s,
        step_seconds=settings.challenge_step_seconds,
        capture_interval_ms=settings.challenge_capture_interval_ms,
        max_frames=settings.challenge_max_frames,
        expires_in=settings.challenge_ttl_s,
    )


@router.post("/login/frame", status_code=204)
async def login_frame(
    challenge_id: str = Form(...),
    file: UploadFile = File(...),
    state: LoginState = Depends(get_login_state),
) -> Response:
    try:
        data = await read_image_upload(file, "frame")
    except HTTPException:
        state.drop_challenge(challenge_id)
        raise
    state.add_frame(challenge_id, data)
    return Response(status_code=204)


@router.post("/login", response_model=LoginResponse)
async def login(
    challenge_id: str = Form(...),
    identity_id: int = Form(...),
    attack_label: str = Form("unlabeled"),
    pipeline: Pipeline = Depends(get_pipeline),
    store: Store = Depends(get_store),
    state: LoginState = Depends(get_login_state),
) -> LoginResponse:
    # The challenge is consumed on ANY use, valid or not.
    c, expired = state.take_challenge(challenge_id)
    if c is None:
        raise HTTPException(400, "unknown or already used challenge")
    if expired:
        raise HTTPException(410, "challenge expired; request a new one")
    if c.identity_id != identity_id:
        raise HTTPException(400, "challenge was issued for a different identity")
    if attack_label not in ATTACK_LABELS:
        raise HTTPException(400, f"attack_label must be one of {sorted(ATTACK_LABELS)}")

    data, ts = c.frames, c.timestamps_ms()
    lo, hi = settings.login_min_frames, settings.challenge_max_frames
    if len(data) < lo:
        raise HTTPException(400, f"expected {lo}-{hi} frames, got {len(data)}")

    ident = await run_in_threadpool(store.get_identity, identity_id)
    template = await run_in_threadpool(store.get_template, identity_id)
    if ident is None or template is None:
        raise HTTPException(404, "identity not found")

    t0 = time.perf_counter()
    try:
        seq = await run_in_threadpool(pipeline.analyze_sequence, data, settings.login_fake_frames)
    except ValueError as e:
        raise HTTPException(400, f"invalid image ({e})")
    ev = evaluate_login(seq, template, c.steps, ts, settings)
    timings = dict(seq.timings_ms)
    timings["analyze_wall"] = round((time.perf_counter() - t0) * 1000.0, 2)

    rec = await run_in_threadpool(
        lambda: store.create_attempt(
            identity_id=identity_id, name=ident["name"], attack_label=attack_label,
            decision=ev.decision.value, similarity=ev.similarity,
            similarity_min=ev.similarity_min, fake_probability=ev.fake_probability,
            liveness_passed=ev.liveness.passed, liveness_reason=ev.liveness.reason,
            frames_received=ev.frames_received, frames_with_face=ev.frames_with_face,
            challenge_id=c.challenge_id, steps=list(c.steps),
            liveness=ev.liveness.model_dump(), timestamps_ms=ts, frames=data,
        )
    )

    # Deleted while the models were running: keep neither the images nor the login.
    if await run_in_threadpool(store.get_identity, identity_id) is None:
        await run_in_threadpool(store.delete_attempt_frames, identity_id)
        raise HTTPException(404, "identity not found")

    token = None
    if ev.decision.value == "ACCEPT":
        token = state.new_session(SessionInfo(
            identity_id=identity_id, name=ident["name"],
            logged_in_at=datetime.now(timezone.utc), attempt_id=rec["attempt_id"],
            similarity=ev.similarity, fake_probability=ev.fake_probability,
        ))

    return LoginResponse(
        decision=ev.decision,
        attempt_id=rec["attempt_id"],
        identity_id=identity_id,
        name=ident["name"],
        similarity=ev.similarity,
        similarity_min=ev.similarity_min,
        fake_probability=ev.fake_probability,
        liveness=ev.liveness,
        thresholds=Thresholds(t_sim=settings.t_sim, t_fake=settings.t_fake),
        frames_received=ev.frames_received,
        frames_with_face=ev.frames_with_face,
        best_frame_index=ev.best_frame_index,
        face_box=ev.face_box,
        session_token=token,
        warnings=ev.warnings,
        timings_ms=timings,
        timestamps_ms=ts,
    )


@router.get("/me", response_model=SessionInfo)
def me(
    authorization: str | None = Header(None),
    state: LoginState = Depends(get_login_state),
) -> SessionInfo:
    info = state.get_session(_bearer(authorization))
    if info is None:
        raise HTTPException(401, "invalid or expired session", headers={"WWW-Authenticate": "Bearer"})
    return info


@router.post("/logout", status_code=204)
def logout(
    authorization: str | None = Header(None),
    state: LoginState = Depends(get_login_state),
) -> Response:
    if not state.end_session(_bearer(authorization)):
        raise HTTPException(401, "invalid or expired session", headers={"WWW-Authenticate": "Bearer"})
    return Response(status_code=204)


@router.get("/attempts", response_model=list[AttemptRecord], dependencies=[Depends(require_admin)])
async def list_attempts(
    limit: int = Query(50, ge=1, le=1000),
    store: Store = Depends(get_store),
) -> list[AttemptRecord]:
    rows = await run_in_threadpool(store.list_attempts, limit)
    return [AttemptRecord(**r) for r in rows]
