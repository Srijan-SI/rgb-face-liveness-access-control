"""
Module Purpose:
    Administrative API key authorization guard (`require_admin_auth`) protecting
    privileged operations (enrollment, user deletion, and audit log export).

Invoked By:
    `app/api/users.py` and `app/api/routes.py` (`/api/auth/verify`).

Dependencies & Data Flow:
    Extracts bearer / `X-Admin-Key` credentials from inbound HTTP headers and
    validates them against `Settings.admin_api_key` using constant-time
    `hmac.compare_digest` to prevent timing side-channel disclosure.

Configurable Parameters:
    `ADMIN_API_KEY`, `APP_ENV` (loaded from `.env`).
"""

from __future__ import annotations

import hmac
from functools import wraps
from typing import Callable

from flask import current_app, jsonify, request


def extract_request_api_key() -> str | None:
    """Extract an administrative API key from `X-Admin-Key` or `Authorization: Bearer`."""
    header_key = request.headers.get("X-Admin-Key", "").strip()
    if header_key:
        return header_key
    auth_header = request.headers.get("Authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            return token
    return None


def verify_admin_credentials(provided_key: str | None) -> tuple[bool, int, str | None]:
    """
    Validate an operator-supplied key against the configured `ADMIN_API_KEY`.

    Security policy:
      - If `ADMIN_API_KEY` is configured: require exact constant-time match
        (401 when missing, 403 when invalid).
      - If `ADMIN_API_KEY` is unset in production (`APP_ENV=production`): fail
        closed with 403 so unconfigured production nodes never expose admin APIs.
    """
    svc = current_app.extensions["access_service"]
    expected_key = svc.settings.admin_api_key

    if not expected_key:
        if svc.settings.app_env.lower() == "production":
            return (
                False,
                403,
                "Administrative endpoints are disabled until ADMIN_API_KEY is configured.",
            )
        return True, 200, None

    if not provided_key:
        return (
            False,
            401,
            "Administrative authorization required. Provide X-Admin-Key header.",
        )

    if not hmac.compare_digest(provided_key.encode("utf-8"), expected_key.encode("utf-8")):
        return False, 403, "Invalid administrative API key."

    return True, 200, None


def require_admin_auth(fn: Callable) -> Callable:
    """Decorator enforcing `ADMIN_API_KEY` authorization on privileged Flask routes."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        ok, status_code, error_msg = verify_admin_credentials(extract_request_api_key())
        if not ok:
            return jsonify({"ok": False, "error": error_msg}), status_code
        return fn(*args, **kwargs)

    return wrapper
