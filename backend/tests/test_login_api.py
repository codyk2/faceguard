"""Login + liveness API with the FakePipeline (see app/api/deps.py for FG: markers)."""
from __future__ import annotations

import json

import pytest

from app.config import settings
from tests.conftest import img

POSE = {
    "turn_left": "FG:YAW=30;",
    "turn_right": "FG:YAW=-30;",
    "look_up": "FG:PITCH=25;",
    "look_down": "FG:PITCH=-25;",
}


def _enroll(client, name="alice", person="alice"):
    r = client.post(
        "/api/enroll",
        data={"name": name},
        files=[("files", (f"e{i}.png", img(f"FG:PERSON={person};", f"#{i}"), "image/png"))
               for i in range(3)],
    )
    assert r.status_code == 200, r.text
    return r.json()["identity_id"]


def _challenge(client, iid):
    r = client.post("/api/login/challenge", data={"identity_id": str(iid)})
    assert r.status_code == 200, r.text
    return r.json()


def _frames(steps, person="alice", extra=(), n_frontal=None, n_per_step=None):
    """Frontal frames, then each step's pose held for n_per_step frames, then frontal.

    Defaults follow the configured challenge schedule (frames every capture_interval_ms), so
    each step's pose falls inside its prompt window.
    """
    from app.config import settings as cfg
    iv = cfg.challenge_capture_interval_ms / 1000.0
    if n_frontal is None:
        n_frontal = round(cfg.challenge_hold_frontal_s / iv)
    if n_per_step is None:
        n_per_step = round(cfg.challenge_step_seconds / iv) - 1
    poses = [""] * n_frontal
    for s in steps:
        poses += [""] + [POSE[s]] * n_per_step
    poses += [""]
    return [img(f"FG:PERSON={person};", p, *extra, f"#{i}") for i, p in enumerate(poses)]


def _login(client, ch, frames, identity_id=None, label="unlabeled", ts=True):
    data = {
        "challenge_id": ch["challenge_id"],
        "identity_id": str(identity_id if identity_id is not None else ch["identity_id"]),
        "attack_label": label,
    }
    if ts:
        from app.config import settings as cfg
        iv = cfg.challenge_capture_interval_ms
        data["timestamps_ms"] = json.dumps([i * iv for i in range(len(frames))])
    files = [("frames", (f"frame{i:02d}.jpg", b, "image/jpeg")) for i, b in enumerate(frames)]
    return client.post("/api/login", data=data, files=files)


@pytest.fixture
def iid(client):
    return _enroll(client)


def test_challenge_shape(client, iid):
    ch = _challenge(client, iid)
    assert ch["identity_id"] == iid and ch["name"] == "alice"
    assert len(ch["steps"]) == settings.challenge_steps
    assert len(set(ch["steps"])) == len(ch["steps"])  # distinct
    assert {"turn_left", "turn_right"} & set(ch["steps"])
    assert ch["max_frames"] == settings.challenge_max_frames
    # the full schedule fits in max_frames at the capture interval (what the client films)
    total_ms = (ch["hold_frontal_s"] + len(ch["steps"]) * ch["step_seconds"]) * 1000
    assert len(range(0, int(total_ms), ch["capture_interval_ms"])) <= ch["max_frames"]
    assert len(_frames(ch["steps"])) <= ch["max_frames"]
    assert ch["expires_in"] == settings.challenge_ttl_s
    assert ch["hold_frontal_s"] > 0 and ch["step_seconds"] > 0 and ch["capture_interval_ms"] > 0
    assert _challenge(client, iid)["challenge_id"] != ch["challenge_id"]


def test_challenge_unknown_identity(client):
    r = client.post("/api/login/challenge", data={"identity_id": "999"})
    assert r.status_code == 404


def test_accept_and_session(client, iid, tmp_path):
    ch = _challenge(client, iid)
    frames = _frames(ch["steps"])
    r = _login(client, ch, frames, label="genuine")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["decision"] == "ACCEPT", body["liveness"]
    assert body["liveness"]["passed"] and body["liveness"]["reason"] is None
    assert body["liveness"]["started_frontal"]
    assert [s["step"] for s in body["liveness"]["steps"]] == ch["steps"]
    assert len(body["liveness"]["yaw"]) == len(frames) == body["frames_received"]
    assert body["frames_with_face"] == len(frames)
    assert body["similarity"] > settings.t_sim and body["similarity_min"] > settings.t_sim
    assert body["fake_probability"] < settings.t_fake
    assert body["best_frame_index"] is not None and body["face_box"] is not None
    assert body["thresholds"] == {"t_sim": settings.t_sim, "t_fake": settings.t_fake}
    token = body["session_token"]
    assert token

    me = client.get("/api/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    m = me.json()
    assert m["identity_id"] == iid and m["name"] == "alice"
    assert m["attempt_id"] == body["attempt_id"]

    assert client.post("/api/logout", headers={"Authorization": f"Bearer {token}"}).status_code == 204
    assert client.get("/api/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401
    assert client.post("/api/logout", headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_me_requires_token(client):
    assert client.get("/api/me").status_code == 401
    assert client.get("/api/me", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert client.get("/api/me", headers={"Authorization": "Basic abc"}).status_code == 401
    assert client.post("/api/logout").status_code == 401


def test_reject_liveness_static(client, iid):
    ch = _challenge(client, iid)
    frame = img("FG:PERSON=alice;")
    body = _login(client, ch, [frame] * 12).json()
    assert body["decision"] == "REJECT_LIVENESS"
    assert body["liveness"]["reason"] == "frames are static (photo?)"
    assert body["liveness"]["frame_motion"] == 0
    assert body["session_token"] is None


def test_reject_liveness_wrong_order(client, iid):
    ch = _challenge(client, iid)
    # swap the last two steps: each pose still lands near its own prompt window, but the
    # final step was done before the one that should precede it
    steps = ch["steps"][:-2] + [ch["steps"][-1], ch["steps"][-2]]
    body = _login(client, ch, _frames(steps)).json()
    assert body["decision"] == "REJECT_LIVENESS"
    assert body["liveness"]["reason"] == "steps completed out of order"
    assert body["session_token"] is None


def test_reject_liveness_missing_step(client, iid):
    ch = _challenge(client, iid)
    body = _login(client, ch, _frames(ch["steps"][:1])).json()
    assert body["decision"] == "REJECT_LIVENESS"
    assert body["liveness"]["reason"] == f"step 2 ({ch['steps'][1]}) not completed"


def test_reject_liveness_reversed_challenge(client, iid):
    # a recording of the reversed sequence: step 1's pose only appears in the last window
    ch = _challenge(client, iid)
    body = _login(client, ch, _frames(list(reversed(ch["steps"])))).json()
    assert body["decision"] == "REJECT_LIVENESS" and body["session_token"] is None


def test_reject_liveness_missing_last_step(client, iid):
    ch = _challenge(client, iid)
    body = _login(client, ch, _frames(ch["steps"][:-1])).json()
    assert body["decision"] == "REJECT_LIVENESS"
    n = len(ch["steps"])
    assert body["liveness"]["reason"] == f"step {n} ({ch['steps'][-1]}) not completed"


def test_reject_fake(client, iid):
    ch = _challenge(client, iid)
    body = _login(client, ch, _frames(ch["steps"], extra=("FG:FAKE",))).json()
    assert body["decision"] == "REJECT_FAKE"
    assert body["fake_probability"] >= settings.t_fake
    assert body["liveness"]["passed"]  # still computed and returned


def test_reject_mismatch_wrong_person(client, iid):
    ch = _challenge(client, iid)
    body = _login(client, ch, _frames(ch["steps"], person="mallory")).json()
    assert body["decision"] == "REJECT_MISMATCH"
    assert body["similarity_min"] < settings.t_sim


def test_reject_mismatch_one_bad_frame(client, iid):
    ch = _challenge(client, iid)
    frames = _frames(ch["steps"])
    frames[5] = img("FG:PERSON=mallory;", POSE[ch["steps"][0]])
    body = _login(client, ch, frames).json()
    assert body["decision"] == "REJECT_MISMATCH"
    assert body["similarity"] > body["similarity_min"]


def test_no_face(client, iid):
    ch = _challenge(client, iid)
    frames = [img("FG:NOFACE", f"#{i}") for i in range(6)] + _frames(ch["steps"])[:4]
    body = _login(client, ch, frames).json()
    assert body["decision"] == "NO_FACE"
    assert body["frames_with_face"] == 4 and body["frames_received"] == 10
    assert body["liveness"]["yaw"][0] is None
    assert body["session_token"] is None


def test_challenge_single_use(client, iid):
    ch = _challenge(client, iid)
    assert _login(client, ch, _frames(ch["steps"])).json()["decision"] == "ACCEPT"
    r = _login(client, ch, _frames(ch["steps"]))
    assert r.status_code == 400 and "already used" in r.json()["detail"]


def test_challenge_consumed_even_on_error(client, iid):
    ch = _challenge(client, iid)
    assert _login(client, ch, _frames(ch["steps"])[:2]).status_code == 400  # too few frames
    r = _login(client, ch, _frames(ch["steps"]))
    assert r.status_code == 400 and "already used" in r.json()["detail"]


def test_challenge_expired(client, iid):
    ch = _challenge(client, iid)
    state = client.app.state.login
    real = state.clock
    state.clock = lambda: real() + settings.challenge_ttl_s + 1
    r = _login(client, ch, _frames(ch["steps"]))
    assert r.status_code == 410 and "expired" in r.json()["detail"]


def test_challenge_wrong_identity(client, iid):
    bob = _enroll(client, name="bob", person="bob")
    ch = _challenge(client, iid)
    r = _login(client, ch, _frames(ch["steps"], person="bob"), identity_id=bob)
    assert r.status_code == 400 and "different identity" in r.json()["detail"]


def test_unknown_challenge(client, iid):
    ch = {"challenge_id": "not-a-challenge", "identity_id": iid}
    r = _login(client, ch, _frames(["turn_left", "turn_right"]))
    assert r.status_code == 400


def test_frame_count_limits(client, iid):
    ch = _challenge(client, iid)
    r = _login(client, ch, _frames(ch["steps"], n_per_step=12))  # > max_frames
    assert r.status_code == 400 and "frames" in r.json()["detail"]


def test_bad_timestamps_and_label(client, iid):
    ch = _challenge(client, iid)
    frames = _frames(ch["steps"])
    r = client.post("/api/login", data={
        "challenge_id": ch["challenge_id"], "identity_id": str(iid),
        "timestamps_ms": "[1, 2]"},
        files=[("frames", (f"f{i}.jpg", b, "image/jpeg")) for i, b in enumerate(frames)])
    assert r.status_code == 400
    ch = _challenge(client, iid)
    assert _login(client, ch, frames, label="bogus").status_code == 400


def test_timestamps_optional(client, iid):
    ch = _challenge(client, iid)
    assert _login(client, ch, _frames(ch["steps"]), ts=False).json()["decision"] == "ACCEPT"


def test_invalid_frame(client, iid):
    ch = _challenge(client, iid)
    frames = _frames(ch["steps"])
    frames[2] = b"garbage"
    r = _login(client, ch, frames)
    assert r.status_code == 400 and "frame 2" in r.json()["detail"]


def test_attempts_logged_and_listed(client, iid, db_path):
    ch_ok = _challenge(client, iid)
    ok = _login(client, ch_ok, _frames(ch_ok["steps"]), label="genuine").json()
    ch = _challenge(client, iid)
    bad = _login(client, ch, [img("FG:PERSON=alice;")] * 8, label="l1_print").json()

    r = client.get("/api/attempts", params={"limit": 10})
    assert r.status_code == 200
    rows = r.json()
    assert [a["attempt_id"] for a in rows] == [bad["attempt_id"], ok["attempt_id"]]  # newest first
    assert rows[0]["attack_label"] == "l1_print" and rows[0]["decision"] == "REJECT_LIVENESS"
    assert rows[0]["liveness_passed"] is False
    assert rows[0]["liveness_reason"] == "frames are static (photo?)"
    assert rows[0]["frames_received"] == 8 and rows[0]["name"] == "alice"
    assert rows[1]["attack_label"] == "genuine" and rows[1]["decision"] == "ACCEPT"
    assert rows[1]["liveness_passed"] is True and rows[1]["similarity_min"] is not None
    assert len(client.get("/api/attempts", params={"limit": 1}).json()) == 1

    # frames saved under <db dir>/attempts/<id>/ (tmp path in tests), traces in the DB
    d = db_path.parent / "attempts" / str(ok["attempt_id"])
    assert sorted(p.name for p in d.iterdir())[:2] == ["frame00.jpg", "frame01.jpg"]
    full = client.app.state.store.get_attempt(ok["attempt_id"], full=True)
    assert full["steps"] == ch_ok["steps"] and full["challenge_id"] == ch_ok["challenge_id"]
    assert full["liveness"]["passed"] is True and len(full["liveness"]["yaw"]) == ok["frames_received"]
