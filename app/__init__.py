"""
Production Flask Application Factory (`app/__init__.py`).

Usage:
    from app import create_app
    flask_app = create_app()
"""

from __future__ import annotations

import atexit

from flask import Flask, jsonify
from werkzeug.exceptions import RequestEntityTooLarge

from app.api import routes_bp, stream_bp, users_bp
from app.config import PROJECT_ROOT, Settings
from app.services.access_service import AccessControlService


def create_app(
    settings: Settings | None = None,
    start_hardware: bool = True,
) -> Flask:
    """Create, wire, and configure the Flask Biometric Access Control application."""
    cfg = settings or Settings.from_env()

    flask_app = Flask(
        __name__,
        template_folder=str(PROJECT_ROOT / "templates"),
        static_folder=str(PROJECT_ROOT / "static"),
    )
    flask_app.config["SECRET_KEY"] = cfg.secret_key
    flask_app.config["MAX_CONTENT_LENGTH"] = cfg.max_upload_mb * 1024 * 1024

    service = AccessControlService(settings=cfg, start_hardware=start_hardware)
    flask_app.extensions["access_service"] = service

    if start_hardware:
        atexit.register(service.shutdown)

    # Register modular API blueprints
    flask_app.register_blueprint(routes_bp)
    flask_app.register_blueprint(stream_bp)
    flask_app.register_blueprint(users_bp)

    @flask_app.errorhandler(RequestEntityTooLarge)
    def handle_payload_too_large(_err):
        return (
            jsonify(
                {
                    "ok": False,
                    "error": f"Request payload exceeds {cfg.max_upload_mb} MB limit.",
                }
            ),
            413,
        )

    return flask_app


__all__ = ["Settings", "create_app"]
