"""
Module Purpose:
    Production Flask application factory (`create_app`) wiring configuration,
    `AccessControlService`, API blueprints, and non-verbose JSON error handlers.

Invoked By:
    `wsgi.py` (Gunicorn/Waitress production server), `app.py` (local development
    runner), and `tests/test_security_and_api.py`.

Dependencies & Data Flow:
    Loads `Settings` from `.env` -> initializes `AccessControlService`
    (SQLAlchemy DB, Fernet cipher, ML pipeline, host webcam stream) -> registers
    `routes_bp`, `stream_bp`, and `users_bp`.

Configurable Parameters:
    All runtime settings via `app.config.Settings`.
"""

from __future__ import annotations

import atexit

from flask import Flask, jsonify
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from app.api import routes_bp, stream_bp, users_bp
from app.config import PROJECT_ROOT, Settings
from app.services.access_service import AccessControlService


def create_app(
    settings: Settings | None = None,
    start_hardware: bool = True,
) -> Flask:
    """Create and configure the Flask Biometric Access Control application."""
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

    @flask_app.errorhandler(HTTPException)
    def handle_http_exception(err: HTTPException):
        # Return concise JSON for API routes without leaking server internals.
        return jsonify({"ok": False, "error": err.description or err.name}), err.code or 500

    @flask_app.errorhandler(Exception)
    def handle_unexpected_exception(_err: Exception):
        # Never expose raw tracebacks in production error responses.
        return jsonify({"ok": False, "error": "Internal server error."}), 500

    return flask_app


__all__ = ["Settings", "create_app"]
