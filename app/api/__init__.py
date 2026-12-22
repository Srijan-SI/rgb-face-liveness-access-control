"""
Module Purpose:
    Public exports for Flask HTTP API blueprints and admin authentication guard.

Invoked By:
    `app/__init__.py`.

Dependencies & Data Flow:
    Aggregates `routes_bp`, `stream_bp`, and `users_bp`.

Configurable Parameters:
    Configured via `app.config.Settings`.
"""

from app.api.routes import routes_bp
from app.api.stream import stream_bp
from app.api.users import users_bp

__all__ = ["routes_bp", "stream_bp", "users_bp"]
