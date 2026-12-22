"""
Production WSGI entry point (`wsgi.py`) for Gunicorn / Waitress deployment.

Example (single worker with threads to maintain exclusive webcam hardware access):
    gunicorn --workers 1 --threads 8 --bind 0.0.0.0:5001 wsgi:app
"""

from __future__ import annotations

from app import create_app

app = create_app(start_hardware=True)
