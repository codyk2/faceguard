"""SQLite persistence for enrolled identities, their per-image embeddings, and the log of
login attempts. Attempt frames are written as JPEG files under
`attempts_dir/<attempt_id>/frameNN.jpg` (default: <db dir>/attempts, i.e. data/attempts).

A new connection is opened per call, so a single Store instance is safe to share
across uvicorn's threadpool. The template is computed on read with
interfaces.make_template (cheap: a handful of 512-d vectors per identity).
"""
from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import numpy as np

from app import config
from app.ml.interfaces import make_template

EMBED_DIM = 512

_SCHEMA = """
CREATE TABLE IF NOT EXISTS identities (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    identity_id INTEGER NOT NULL REFERENCES identities(id) ON DELETE CASCADE,
    vector      BLOB NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_embeddings_identity ON embeddings(identity_id);
CREATE TABLE IF NOT EXISTS attempts (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at       TEXT NOT NULL,
    identity_id      INTEGER,            -- no FK: keep the log if the identity is deleted
    name             TEXT,
    attack_label     TEXT NOT NULL,
    decision         TEXT NOT NULL,
    similarity       REAL,
    similarity_min   REAL,
    fake_probability REAL,
    liveness_passed  INTEGER NOT NULL,
    liveness_reason  TEXT,
    frames_received  INTEGER NOT NULL,
    frames_with_face INTEGER,
    challenge_id     TEXT,
    steps_json       TEXT,               -- challenge steps, in order
    liveness_json    TEXT,               -- full LivenessResult (yaw/pitch traces, steps, motion)
    timestamps_json  TEXT,
    frames_dir       TEXT
);
CREATE INDEX IF NOT EXISTS idx_attempts_label ON attempts(attack_label);
"""

ATTEMPT_FIELDS = (
    "attempt_id", "created_at", "identity_id", "name", "attack_label", "decision",
    "similarity", "similarity_min", "fake_probability", "liveness_passed",
    "liveness_reason", "frames_received",
)


class DuplicateNameError(Exception):
    """An identity with this name already exists."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_blob(vec: np.ndarray) -> bytes:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.shape != (EMBED_DIM,):
        raise ValueError(f"embedding must have shape ({EMBED_DIM},), got {arr.shape}")
    return arr.tobytes()


def _from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()


class Store:
    def __init__(self, db_path: Path | str | None = None,
                 attempts_dir: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else Path(config.DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.attempts_dir = (Path(attempts_dir) if attempts_dir is not None
                             else self.db_path.parent / "attempts")
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:  # commit on success, rollback on error
                yield conn
        finally:
            conn.close()

    # ---- writes -----------------------------------------------------------
    def create_identity(self, name: str, embeddings: list[np.ndarray]) -> dict:
        if not embeddings:
            raise ValueError("at least one embedding is required")
        blobs = [_to_blob(e) for e in embeddings]
        now = _now()
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    "INSERT INTO identities (name, created_at) VALUES (?, ?)", (name, now)
                )
                identity_id = cur.lastrowid
                conn.executemany(
                    "INSERT INTO embeddings (identity_id, vector, created_at) VALUES (?, ?, ?)",
                    [(identity_id, b, now) for b in blobs],
                )
        except sqlite3.IntegrityError as exc:
            raise DuplicateNameError(name) from exc
        return {
            "identity_id": identity_id,
            "name": name,
            "images_used": len(blobs),
            "created_at": datetime.fromisoformat(now),
        }

    def delete_attempt_frames(self, identity_id: int) -> None:
        """Delete the images saved from login attempts for an identity. The log rows stay."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id FROM attempts WHERE identity_id = ?", (identity_id,)
            ).fetchall()
        for r in rows:
            d = self.attempts_dir / str(r["id"])
            if d.exists():
                shutil.rmtree(d)
        with self._connect() as conn:
            conn.execute(
                "UPDATE attempts SET frames_dir = NULL WHERE identity_id = ?", (identity_id,)
            )

    def delete_identity(self, identity_id: int) -> bool:
        # Images first: if removing them fails, the identity is still there to retry.
        self.delete_attempt_frames(identity_id)
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM identities WHERE id = ?", (identity_id,))
            return cur.rowcount > 0

    # ---- reads ------------------------------------------------------------
    def name_exists(self, name: str) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT 1 FROM identities WHERE name = ?", (name,)).fetchone()
            return row is not None

    def list_identities(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT i.id, i.name, i.created_at, COUNT(e.id) AS n
                FROM identities i LEFT JOIN embeddings e ON e.identity_id = i.id
                GROUP BY i.id ORDER BY i.id
                """
            ).fetchall()
        return [
            {
                "identity_id": r["id"],
                "name": r["name"],
                "images_used": r["n"],
                "created_at": datetime.fromisoformat(r["created_at"]),
            }
            for r in rows
        ]

    def get_identity(self, identity_id: int) -> dict | None:
        for ident in self.list_identities():
            if ident["identity_id"] == identity_id:
                return ident
        return None

    def get_embeddings(self, identity_id: int) -> list[np.ndarray]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT vector FROM embeddings WHERE identity_id = ? ORDER BY id",
                (identity_id,),
            ).fetchall()
        return [_from_blob(r["vector"]) for r in rows]

    def get_template(self, identity_id: int) -> np.ndarray | None:
        """Re-normalised mean embedding, or None if the identity is unknown."""
        embs = self.get_embeddings(identity_id)
        if not embs:
            return None
        return make_template(embs)

    # ---- login attempts ---------------------------------------------------
    def create_attempt(
        self,
        *,
        identity_id: int | None,
        name: str | None,
        attack_label: str,
        decision: str,
        similarity: float | None,
        similarity_min: float | None,
        fake_probability: float | None,
        liveness_passed: bool,
        liveness_reason: str | None,
        frames_received: int,
        frames_with_face: int | None = None,
        challenge_id: str | None = None,
        steps: list[str] | None = None,
        liveness: dict | None = None,
        timestamps_ms: list[float] | None = None,
        frames: list[bytes] | None = None,
    ) -> dict:
        """Insert one attempt (and save its frames). Returns the AttemptRecord fields."""
        now = _now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO attempts (created_at, identity_id, name, attack_label, decision,
                    similarity, similarity_min, fake_probability, liveness_passed,
                    liveness_reason, frames_received, frames_with_face, challenge_id,
                    steps_json, liveness_json, timestamps_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (now, identity_id, name, attack_label, decision, similarity, similarity_min,
                 fake_probability, int(bool(liveness_passed)), liveness_reason,
                 frames_received, frames_with_face, challenge_id,
                 json.dumps(steps) if steps is not None else None,
                 json.dumps(liveness) if liveness is not None else None,
                 json.dumps(timestamps_ms) if timestamps_ms is not None else None),
            )
            attempt_id = cur.lastrowid
        if frames:
            d = self.attempts_dir / str(attempt_id)
            d.mkdir(parents=True, exist_ok=True)
            for i, data in enumerate(frames):
                (d / f"frame{i:02d}.jpg").write_bytes(data)
            with self._connect() as conn:
                conn.execute("UPDATE attempts SET frames_dir = ? WHERE id = ?", (str(d), attempt_id))
        return self.get_attempt(attempt_id)

    @staticmethod
    def _attempt_row(r: sqlite3.Row, full: bool = False) -> dict:
        out = {
            "attempt_id": r["id"],
            "created_at": datetime.fromisoformat(r["created_at"]),
            "identity_id": r["identity_id"],
            "name": r["name"],
            "attack_label": r["attack_label"],
            "decision": r["decision"],
            "similarity": r["similarity"],
            "similarity_min": r["similarity_min"],
            "fake_probability": r["fake_probability"],
            "liveness_passed": bool(r["liveness_passed"]),
            "liveness_reason": r["liveness_reason"],
            "frames_received": r["frames_received"],
        }
        if full:
            out.update(
                frames_with_face=r["frames_with_face"],
                challenge_id=r["challenge_id"],
                steps=json.loads(r["steps_json"]) if r["steps_json"] else None,
                liveness=json.loads(r["liveness_json"]) if r["liveness_json"] else None,
                timestamps_ms=json.loads(r["timestamps_json"]) if r["timestamps_json"] else None,
                frames_dir=r["frames_dir"],
            )
        return out

    def get_attempt(self, attempt_id: int, full: bool = False) -> dict | None:
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM attempts WHERE id = ?", (attempt_id,)).fetchone()
        return None if r is None else self._attempt_row(r, full)

    def list_attempts(self, limit: int | None = 50, full: bool = False) -> list[dict]:
        """Newest first. limit=None -> all."""
        sql = "SELECT * FROM attempts ORDER BY id DESC"
        params: tuple = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (int(limit),)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._attempt_row(r, full) for r in rows]
