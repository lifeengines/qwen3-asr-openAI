"""Optional Bearer API key authentication."""

from __future__ import annotations

import os

from fastapi import HTTPException, Request, WebSocket

API_KEY = (os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()


def auth_enabled() -> bool:
    return bool(API_KEY)


is_auth_enabled = auth_enabled


def extract_bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    return token.strip()


def verify_authorization(authorization: str | None) -> None:
    if not auth_enabled():
        return
    token = extract_bearer_token(authorization)
    if token != API_KEY:
        raise HTTPException(
            status_code=401,
            detail="Incorrect API key provided. You can find your API key in your service settings.",
        )


async def verify_http_request(request: Request) -> None:
    if request.url.path == "/health" or not auth_enabled():
        return
    verify_authorization(request.headers.get("authorization"))


async def verify_websocket(websocket: WebSocket) -> bool:
    if not auth_enabled():
        return True
    token = extract_bearer_token(websocket.headers.get("authorization"))
    if token != API_KEY:
        await websocket.close(code=1008, reason="Unauthorized")
        return False
    return True
