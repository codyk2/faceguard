"""Admin token (app/api/admin.py) and what deleting an identity removes."""
from __future__ import annotations

import stat

import pytest

from app.api.admin import load_admin_token
from app.api.deps import FakePipeline
from tests.conftest import img
from tests.test_login_api import _challenge, _enroll, _frames, _login


@pytest.mark.parametrize("token", [None, "", "wrong", "wröng"])
def test_admin_endpoints_need_the_token(client, token):
    iid = _enroll(client)
    client.headers.pop("X-Admin-Token")
    headers = {} if token is None else {"X-Admin-Token": token.encode()}
    files = [("files", ("a.png", img("FG:PERSON=bob;"), "image/png"))]
    assert client.post("/api/enroll", data={"name": "bob"}, files=files, headers=headers).status_code == 401
    assert client.delete(f"/api/identities/{iid}", headers=headers).status_code == 401
    assert client.get("/api/attempts", headers=headers).status_code == 401
    assert [i["name"] for i in client.get("/api/identities").json()] == ["alice"]


def test_login_does_not_need_the_admin_token(client):
    iid = _enroll(client)
    client.headers.pop("X-Admin-Token")
    ch = _challenge(client, iid)
    assert _login(client, ch, _frames(ch["steps"])).json()["decision"] == "ACCEPT"


def test_a_login_session_is_not_an_admin_token(client):
    iid = _enroll(client)
    ch = _challenge(client, iid)
    token = _login(client, ch, _frames(ch["steps"])).json()["session_token"]
    r = client.get("/api/attempts", headers={"X-Admin-Token": token})
    assert r.status_code == 401


def test_token_generated_once_and_private(tmp_path, monkeypatch):
    monkeypatch.delenv("FACEGUARD_ADMIN_TOKEN", raising=False)
    token = load_admin_token(tmp_path)
    assert len(token) >= 32 and load_admin_token(tmp_path) == token
    assert stat.S_IMODE((tmp_path / "admin_token").stat().st_mode) == 0o600
    monkeypatch.setenv("FACEGUARD_ADMIN_TOKEN", "from-env")
    assert load_admin_token(tmp_path) == "from-env"


def test_empty_token_file_is_an_error(tmp_path, monkeypatch):
    monkeypatch.delenv("FACEGUARD_ADMIN_TOKEN", raising=False)
    (tmp_path / "admin_token").write_text("\n")
    with pytest.raises(RuntimeError, match="empty"):
        load_admin_token(tmp_path)


def test_delete_removes_images_and_sessions(client, db_path):
    alice, bob = _enroll(client), _enroll(client, name="bob", person="bob")
    done = {}
    for iid, person in ((alice, "alice"), (bob, "bob")):
        ch = _challenge(client, iid)
        done[person] = _login(client, ch, _frames(ch["steps"], person=person)).json()
    attempts = db_path.parent / "attempts"
    assert client.delete(f"/api/identities/{alice}").status_code == 204

    assert not (attempts / str(done["alice"]["attempt_id"])).exists()
    assert list((attempts / str(done["bob"]["attempt_id"])).iterdir())  # untouched
    row = client.app.state.store.get_attempt(done["alice"]["attempt_id"], full=True)
    assert row["frames_dir"] is None and row["decision"] == "ACCEPT"  # the log row stays
    for person, status in (("alice", 401), ("bob", 200)):
        headers = {"Authorization": f"Bearer {done[person]['session_token']}"}
        assert client.get("/api/me", headers=headers).status_code == status


def test_deleted_during_login_keeps_nothing(client, db_path):
    iid = _enroll(client)

    class DeletesMidway(FakePipeline):
        def analyze_sequence(self, frames, n_fake=3):
            client.app.state.store.delete_identity(iid)
            return super().analyze_sequence(frames, n_fake)

    ch = _challenge(client, iid)
    client.app.state.pipeline = DeletesMidway()
    assert _login(client, ch, _frames(ch["steps"])).status_code == 404
    assert not list((db_path.parent / "attempts").rglob("*.jpg"))
    assert not client.app.state.login.sessions
