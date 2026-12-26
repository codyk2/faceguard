"""Admin token for the endpoints that change or expose other people's data.

Enrolling, deleting an identity and reading the attempt log need `X-Admin-Token`. The token is
FACEGUARD_ADMIN_TOKEN if set; otherwise one is generated on first start and kept in
`<db dir>/admin_token` (data/admin_token by default, readable only by the owner).
"""
from __future__ import annotations

import os
import secrets
from pathlib import Path

from fastapi import Header, HTTPException, Request

TOKEN_ENV = "FACEGUARD_ADMIN_TOKEN"


def load_admin_token(data_dir: Path) -> str:
    token = os.getenv(TOKEN_ENV, "").strip()
    if token:
        return token
    path = data_dir / "admin_token"
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        token = path.read_text().strip()
        if not token:
            raise RuntimeError(f"{path} is empty; delete it to generate a new admin token")
        return token
    token = secrets.token_urlsafe(24)
    with os.fdopen(fd, "w") as f:
        f.write(token + "\n")
    return token


def require_admin(request: Request, x_admin_token: str | None = Header(None)) -> None:
    expected: str = request.app.state.admin_token
    if not secrets.compare_digest((x_admin_token or "").encode(), expected.encode()):
        raise HTTPException(401, "admin token missing or wrong")
