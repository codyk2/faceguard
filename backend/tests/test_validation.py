"""Input validation and error handling (app/api/uploads.py, app/main.py GuardMiddleware)."""
from __future__ import annotations

import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.api.deps import FakePipeline
from app.config import settings
from app.main import create_app
from tests.conftest import img
from tests.test_login_api import _challenge, _enroll, _frames, _login


def png(w: int, h: int) -> bytes:
    buf = io.BytesIO()
    Image.new("L", (w, h)).save(buf, format="PNG")
    return buf.getvalue()


def _detect(client, blob, ctype="image/png", name="x.png"):
    return client.post("/api/detect", files={"file": (name, blob, ctype)})


def _verify(client, iid, blob, ctype="image/png"):
    return client.post("/api/verify", data={"identity_id": str(iid)},
                       files={"file": ("p.png", blob, ctype)})


def _enroll_blobs(client, name, blobs, ctype="image/png"):
    return client.post("/api/enroll", data={"name": name},
                       files=[("files", (f"e{i}.png", b, ctype)) for i, b in enumerate(blobs)])


# ---- size -> 413 -------------------------------------------------------------------------

@pytest.fixture
def small_cap(monkeypatch):
    monkeypatch.setattr(settings, "max_upload_bytes", 1024)
    return 1024


def test_oversized_file_413_all_endpoints(client, small_cap):
    iid = _enroll(client)
    big = img("FG:PERSON=alice;", "x" * small_cap)
    ok = img("FG:PERSON=alice;")

    r = _detect(client, big)
    assert r.status_code == 413 and "1024 bytes limit" in r.json()["detail"]
    assert _verify(client, iid, big).status_code == 413

    r = _enroll_blobs(client, "bob", [ok, big])
    assert r.status_code == 413 and "image 1" in r.json()["detail"]
    assert all(i["name"] != "bob" for i in client.get("/api/identities").json())

    ch = _challenge(client, iid)
    frames = _frames(ch["steps"])
    frames[4] = big
    r = _login(client, ch, frames)
    assert r.status_code == 413 and "frame 4" in r.json()["detail"]


def test_file_at_cap_is_accepted(client, small_cap):
    blob = img("FG:PERSON=a;")
    blob += b"x" * (small_cap - len(blob))
    assert len(blob) == small_cap
    assert _detect(client, blob).status_code == 200


def test_request_content_length_413(client, monkeypatch):
    monkeypatch.setattr(settings, "max_request_bytes", 2000)
    r = _detect(client, img("FG:PERSON=a;", "x" * 3000))
    assert r.status_code == 413 and "request body" in r.json()["detail"]


# ---- type -> 415 -------------------------------------------------------------------------

@pytest.mark.parametrize("ctype", ["text/plain", "image/gif", "application/pdf", "image/heic"])
def test_wrong_type_415(client, ctype):
    r = _detect(client, img("FG:PERSON=a;"), ctype=ctype)
    assert r.status_code == 415
    assert ctype in r.json()["detail"] and "JPEG, PNG or WEBP" in r.json()["detail"]


def test_wrong_type_415_enroll_and_login(client):
    iid = _enroll(client)
    r = _enroll_blobs(client, "bob", [img("FG:PERSON=bob;")], ctype="image/gif")
    assert r.status_code == 415
    ch = _challenge(client, iid)
    data = {"challenge_id": ch["challenge_id"], "identity_id": str(iid)}
    files = [("frames", (f"f{i}.txt", b, "text/plain"))
             for i, b in enumerate(_frames(ch["steps"]))]
    r = client.post("/api/login", data=data, files=files)
    assert r.status_code == 415 and "frame 0" in r.json()["detail"]


@pytest.mark.parametrize("ctype", ["application/octet-stream", ""])
def test_untyped_upload_sniffed(client, ctype):
    # JPEG/PNG/WEBP magic: accepted; anything else: 415
    assert _detect(client, img("FG:PERSON=a;"), ctype=ctype).status_code == 200
    assert _detect(client, b"\xff\xd8\xff\xe0FG:PERSON=a;", ctype=ctype).status_code == 200
    assert _detect(client, b"RIFF\0\0\0\0WEBPFG:PERSON=a;", ctype=ctype).status_code == 200
    r = _detect(client, b"GIF89a FG:PERSON=a;", ctype=ctype)
    assert r.status_code == 415 and "no content type" in r.json()["detail"]


def test_declared_type_with_params_ok(client):
    assert _detect(client, img("FG:PERSON=a;"), ctype="image/png; charset=binary").status_code == 200


# ---- dimensions -> 400 -------------------------------------------------------------------

def test_oversized_dimensions_400(client):
    side = settings.max_image_side
    r = _detect(client, png(side + 1, 8))
    assert r.status_code == 400
    assert f"{side + 1}x8" in r.json()["detail"] and f"max {side}" in r.json()["detail"]
    assert _detect(client, png(8, side + 1)).status_code == 400
    assert _detect(client, png(side, 8)).status_code == 200  # boundary is allowed


def test_oversized_dimensions_enroll_and_login(client):
    iid = _enroll(client)
    big = png(settings.max_image_side + 1, 4)
    r = _enroll_blobs(client, "bob", [img("FG:PERSON=bob;"), big])
    assert r.status_code == 400 and "image 1" in r.json()["detail"]
    ch = _challenge(client, iid)
    frames = _frames(ch["steps"])
    frames[0] = big
    r = _login(client, ch, frames)
    assert r.status_code == 400 and "frame 0" in r.json()["detail"]


def test_undecodable_still_invalid_image(client):
    # bytes PIL cannot read go to the pipeline, which reports the usual "invalid image"
    r = _detect(client, b"not an image")
    assert r.status_code == 400 and r.json()["detail"] == "invalid image"


# ---- name -> 400 -------------------------------------------------------------------------

def _enroll_name(client, name):
    return _enroll_blobs(client, name, [img("FG:PERSON=n;")])


def test_name_length(client):
    n = settings.max_name_len
    r = _enroll_name(client, "a" * (n + 1))
    assert r.status_code == 400 and f"at most {n} characters" in r.json()["detail"]
    r = _enroll_name(client, "  " + "b" * n + "  ")  # stripped before measuring
    assert r.status_code == 200 and r.json()["name"] == "b" * n


@pytest.mark.parametrize("name", ["", "   ", "\t\n"])
def test_name_empty(client, name):
    r = _enroll_name(client, name)
    assert r.status_code in (400, 422)
    assert isinstance(r.json()["detail"], str)


@pytest.mark.parametrize("name", ["bad\nname", "nul\x00byte", "tab\tin", "rtl‮override", "bell\x07"])
def test_name_control_chars(client, name):
    r = _enroll_name(client, name)
    assert r.status_code == 400 and "control characters" in r.json()["detail"]


def test_name_unicode_ok(client):
    r = _enroll_name(client, "José Núñez-O'Brien")
    assert r.status_code == 200 and r.json()["name"] == "José Núñez-O'Brien"


# ---- timestamps -> 400 -------------------------------------------------------------------

@pytest.mark.parametrize("raw,needle", [
    ("not json", "could not parse"),
    ('{"a": 1}', "got a JSON dict"),
    ("42", "got a JSON int"),
    ("NaN", "got a JSON float"),
])
def test_malformed_timestamps_400(client, raw, needle):
    iid = _enroll(client)
    ch = _challenge(client, iid)
    frames = _frames(ch["steps"])
    r = client.post("/api/login", data={
        "challenge_id": ch["challenge_id"], "identity_id": str(iid), "timestamps_ms": raw},
        files=[("frames", (f"f{i}.jpg", b, "image/jpeg")) for i, b in enumerate(frames)])
    assert r.status_code == 400
    assert "timestamps_ms must be a JSON list" in r.json()["detail"] and needle in r.json()["detail"]


@pytest.mark.parametrize("bad", ['"10"', "NaN", "Infinity", "true", "null", "[1]"])
def test_bad_timestamp_entry_400(client, bad):
    iid = _enroll(client)
    ch = _challenge(client, iid)
    frames = _frames(ch["steps"])
    good = [i * 300 for i in range(len(frames))]
    raw = json.dumps(good[:3])[:-1] + f", {bad}, " + json.dumps(good[4:])[1:]
    r = client.post("/api/login", data={
        "challenge_id": ch["challenge_id"], "identity_id": str(iid), "timestamps_ms": raw},
        files=[("frames", (f"f{i}.jpg", b, "image/jpeg")) for i, b in enumerate(frames)])
    assert r.status_code == 400 and "entry 3" in r.json()["detail"], r.text


def test_timestamp_count_mismatch_400(client):
    iid = _enroll(client)
    ch = _challenge(client, iid)
    frames = _frames(ch["steps"])
    r = client.post("/api/login", data={
        "challenge_id": ch["challenge_id"], "identity_id": str(iid), "timestamps_ms": "[1, 2]"},
        files=[("frames", (f"f{i}.jpg", b, "image/jpeg")) for i, b in enumerate(frames)])
    assert r.status_code == 400 and f"2 entries for {len(frames)} frames" in r.json()["detail"]


# ---- challenge lifecycle -----------------------------------------------------------------

def test_expired_then_reused_challenge(client):
    iid = _enroll(client)
    ch = _challenge(client, iid)
    state = client.app.state.login
    real = state.clock
    state.clock = lambda: real() + settings.challenge_ttl_s + 1
    r = _login(client, ch, _frames(ch["steps"]))
    assert r.status_code == 410 and r.json()["detail"] == "challenge expired; request a new one"
    state.clock = real
    r = _login(client, ch, _frames(ch["steps"]))  # consumed by the expired attempt
    assert r.status_code == 400 and r.json()["detail"] == "unknown or already used challenge"


# ---- 422 is readable ---------------------------------------------------------------------

def test_validation_422_readable(client):
    r = client.post("/api/verify", data={"identity_id": "abc"},
                    files={"file": ("p.png", img("FG:PERSON=a;"), "image/png")})
    assert r.status_code == 422
    body = r.json()
    assert isinstance(body["detail"], str) and body["detail"].startswith("invalid request: identity_id")
    assert body["errors"]
    r = client.post("/api/detect")
    assert r.status_code == 422 and "file: Field required" in r.json()["detail"]


# ---- unexpected errors -> 500 JSON -------------------------------------------------------

class ExplodingPipeline(FakePipeline):
    def analyze(self, image_bytes):
        raise RuntimeError("boom: secret internal detail")

    def analyze_sequence(self, frames, n_fake=3):
        raise RuntimeError("boom")


@pytest.fixture
def exploding_client(db_path):
    app = create_app(db_path=db_path, pipeline=ExplodingPipeline())
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def test_unexpected_pipeline_exception_500(exploding_client, caplog):
    r = exploding_client.post(
        "/api/detect", files={"file": ("x.png", img("FG:PERSON=a;"), "image/png")},
        headers={"Origin": "http://localhost:5173"},
    )
    assert r.status_code == 500
    body = r.json()
    assert body["detail"] == "internal error"
    assert isinstance(body["request_id"], str) and len(body["request_id"]) == 8
    assert "secret" not in r.text
    # still carries CORS headers, so the browser can read the JSON
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert body["request_id"] in caplog.text and "RuntimeError" in caplog.text


def test_unexpected_exception_500_login(exploding_client):
    c = exploding_client
    c.app.state.pipeline = FakePipeline()
    iid = _enroll(c)
    c.app.state.pipeline = ExplodingPipeline()
    ch = _challenge(c, iid)
    r = _login(c, ch, _frames(ch["steps"]))
    assert r.status_code == 500 and r.json()["detail"] == "internal error"


# ---- model loading failure -> degraded /health + 503 -------------------------------------

@pytest.fixture
def degraded_client(db_path, monkeypatch):
    import app.ml.pipeline as ml_pipeline

    def broken():
        raise FileNotFoundError("buffalo_l not found")

    monkeypatch.delenv("FACEGUARD_FAKE_PIPELINE", raising=False)
    monkeypatch.setattr(ml_pipeline, "load_pipeline", broken)
    app = create_app(db_path=db_path)
    with TestClient(app) as c:
        yield c


def test_model_load_failure_degraded(degraded_client):
    c = degraded_client
    h = c.get("/api/health")
    assert h.status_code == 200
    body = h.json()
    assert body["status"] == "degraded" and body["models_loaded"] is False
    assert "FileNotFoundError" in body["reason"] and "buffalo_l" in body["reason"]
    # model endpoints: clear 503; store-only endpoints keep working
    r = c.post("/api/detect", files={"file": ("x.png", img("FG:PERSON=a;"), "image/png")})
    assert r.status_code == 503 and "not loaded" in r.json()["detail"]
    assert c.get("/api/identities").status_code == 200


def test_health_ok_has_no_reason(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["reason"] is None
