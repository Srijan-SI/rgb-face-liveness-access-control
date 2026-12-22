"""
Module Purpose:
    Production WSGI entrypoint (`wsgi:app`) for Gunicorn, Waitress, or
    containerized deployments.

Invoked By:
    Gunicorn (`gunicorn --workers 1 --threads 8 --bind 0.0.0.0:5001 wsgi:app`)
    and `Dockerfile` CMD.

Dependencies & Data Flow:
    Imports `create_app` from `app/__init__.py`, loads `.env` configuration,
    pre-loads AI models, initializes SQLAlchemy, and exposes the WSGI callable.

Configurable Parameters:
    All runtime settings via `.env` / container environment variables.
"""

from __future__ import annotations

from app import create_app

app = create_app(start_hardware=True)
