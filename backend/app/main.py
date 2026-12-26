"""FastAPI entrypoint: `uvicorn app.main:app`.

Set FACEGUARD_FAKE_PIPELINE=1 to run without models (deterministic fake, see app/api/deps.py).
"""
from __future__ import annotations

import os

os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

import json  # noqa: E402
import logging  # noqa: E402
import secrets  # noqa: E402
from contextlib import asynccontextmanager  # noqa: E402
from pathlib import Path  # noqa: E402

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402

from app.api.admin import load_admin_token  # noqa: E402
from app.api.login import LoginState  # noqa: E402
from app.api.login import router as login_router  # noqa: E402
from app.api.routes import router  # noqa: E402
from app.api.uploads import human_bytes  # noqa: E402
from app.config import settings  # noqa: E402
from app.ml.interfaces import Pipeline  # noqa: E402
from app.store import Store  # noqa: E402

log = logging.getLogger("faceguard")


def _use_fake() -> bool:
    return os.getenv("FACEGUARD_FAKE_PIPELINE", "").lower() in {"1", "true", "yes"}


async def _send_json(send, status: int, body: dict) -> None:
    payload = json.dumps(body).encode()
    await send({"type": "http.response.start", "status": status, "headers": [
        (b"content-type", b"application/json"), (b"content-length", str(len(payload)).encode()),
    ]})
    await send({"type": "http.response.body", "body": payload})


class GuardMiddleware:
    """Pure ASGI, installed inside CORS so its responses still carry CORS headers.

    - Content-Length above settings.max_request_bytes -> 413 before the body is parsed
      (per-file limits are enforced again while reading, app/api/uploads.py).
    - Any unhandled exception -> 500 {"detail": "internal error", "request_id": ...},
      with the traceback logged under that id.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        for k, v in scope.get("headers", []):
            if k == b"content-length":
                try:
                    too_big = int(v) > settings.max_request_bytes
                except ValueError:
                    too_big = False
                if too_big:
                    return await _send_json(send, 413, {"detail": (
                        f"request body is larger than the {human_bytes(settings.max_request_bytes)} limit"
                    )})
        started = False

        async def send_wrapper(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            request_id = secrets.token_hex(4)
            log.exception("unhandled error [request_id=%s] %s %s",
                          request_id, scope.get("method"), scope.get("path"))
            if started:  # too late to send a clean error; let the server close the connection
                raise
            await _send_json(send, 500, {"detail": "internal error", "request_id": request_id})


async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """FastAPI's 422 detail is a list of dicts; turn it into one readable sentence."""
    parts = []
    for e in exc.errors():
        loc = [str(x) for x in e.get("loc", ()) if x not in ("body", "query", "path", "header", "form")]
        parts.append(f"{'.'.join(loc) or 'request'}: {e.get('msg', 'invalid value')}")
    return JSONResponse(status_code=422, content={
        "detail": "invalid request: " + "; ".join(parts),
        "errors": json.loads(json.dumps(exc.errors(), default=str)),
    })


def create_app(db_path: Path | str | None = None, pipeline: Pipeline | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.store = Store(db_path)
        app.state.admin_token = load_admin_token(app.state.store.db_path.parent)
        app.state.login = LoginState()  # in-memory challenges + sessions
        if pipeline is not None:
            app.state.pipeline = pipeline
        elif _use_fake():
            from app.api.deps import FakePipeline

            log.warning("FACEGUARD_FAKE_PIPELINE set: using deterministic fake pipeline")
            app.state.pipeline = FakePipeline()
        else:
            # A model-loading failure must not kill the server: /health reports "degraded"
            # with the reason, and model endpoints return 503 (app/api/deps.get_pipeline).
            app.state.pipeline = None
            app.state.pipeline_error = None
            try:
                from app.ml.pipeline import load_pipeline

                app.state.pipeline = load_pipeline()
            except Exception as e:
                log.exception("model loading failed; serving in degraded mode")
                app.state.pipeline_error = f"model loading failed: {type(e).__name__}: {e}"[:500]
        yield

    app = FastAPI(title="FaceGuard", version="0.1.0", lifespan=lifespan)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_middleware(GuardMiddleware)  # added first = inside CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router, prefix="/api")
    app.include_router(login_router, prefix="/api")
    return app


app = create_app()
