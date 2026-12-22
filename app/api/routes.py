"""
Module Purpose:
    Dashboard HTML entrypoint, readiness healthcheck (`/api/health`), and
    administrative API-key verification endpoint (`/api/auth/verify`).

Invoked By:
    Registered as `routes_bp` by `app/__init__.py`.

Dependencies & Data Flow:
    Delegates system telemetry queries to `AccessControlService` and admin
    key checks to `app/api/auth.py` without touching DB or ML internals directly.

Configurable Parameters:
    `ADMIN_API_KEY`, `ARC_COSINE_THRESHOLD`, `TOP2_MARGIN_THRESHOLD`, `PORT`.
"""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, render_template, request

from app.api.auth import extract_request_api_key, verify_admin_credentials
from app.services.access_service import AccessControlService

routes_bp = Blueprint("routes", __name__)


def _service() -> AccessControlService:
    return current_app.extensions["access_service"]


@routes_bp.get("/")
def index():
    """Render the executive biometric dashboard template."""
    svc = _service()
    cfg = svc.settings
    return render_template(
        "index.html",
        threshold=cfg.strict_threshold,
        top2_margin=cfg.top2_margin,
        frame_skip=cfg.frame_skip,
        cooldown=cfg.cooldown_sec,
        adaptive_learning=cfg.adaptive_learning,
        adaptive_max_templates=cfg.adaptive_max_templates,
        admin_auth_required=bool(cfg.admin_api_key),
        encryption_at_rest=svc.cipher.enabled,
        lan_url=svc.lan_url,
        port=cfg.port,
    )


@routes_bp.get("/api/health")
def api_health():
    """Return structured readiness telemetry (DB, encryption, camera, model manifest)."""
    payload = _service().get_health_payload()
    status_code = 200 if payload["status"] == "ok" else 503
    return jsonify(payload), status_code


@routes_bp.post("/api/auth/verify")
def api_auth_verify():
    """Validate an operator-provided `ADMIN_API_KEY` for dashboard unlock."""
    payload = request.get_json(silent=True)
    provided = extract_request_api_key()
    if not provided and isinstance(payload, dict):
        raw_key = payload.get("api_key")
        if isinstance(raw_key, str) and raw_key.strip():
            provided = raw_key.strip()

    ok, status_code, error_msg = verify_admin_credentials(provided)
    if not ok:
        return jsonify({"ok": False, "authenticated": False, "error": error_msg}), status_code
    return jsonify({"ok": True, "authenticated": True}), 200
