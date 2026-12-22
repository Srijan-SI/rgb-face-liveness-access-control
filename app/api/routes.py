"""Page rendering & production healthcheck routes (`app/api/routes.py`)."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, render_template

from app.services.access_service import AccessControlService

routes_bp = Blueprint("routes", __name__)


def _service() -> AccessControlService:
    return current_app.extensions["access_service"]


@routes_bp.get("/")
def index():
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
        lan_url=svc.lan_url,
        port=cfg.port,
    )


@routes_bp.get("/api/health")
def api_health():
    """Production readiness & liveness probe (DB, camera, and AI model manifest)."""
    payload = _service().get_health_payload()
    status_code = 200 if payload["status"] == "ok" else 503
    return jsonify(payload), status_code
