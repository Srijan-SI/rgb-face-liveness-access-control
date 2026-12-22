"""
Module Purpose:
    Local development server runner (`app.py`) invoking `app.create_app()` with
    optional CLI overrides and automatic local browser launch.

Invoked By:
    `scripts/run.sh`, `scripts/run.bat`, or direct invocation (`python app.py`).

Dependencies & Data Flow:
    Parses optional CLI flags -> builds `Settings.from_env(...)` -> starts
    Flask's threaded server bound to `HOST:PORT` -> gracefully disposes camera
    and database pools on `CTRL+C`.

Configurable Parameters:
    `--host`, `--port`, `--camera`, `--database-url`, `--threshold`, `--margin`,
    `--frame-skip`, `--min-sharpness`, `--cooldown`, `--no-adaptive`,
    `--no-browser` (defaults sourced from `.env`).
"""

from __future__ import annotations

import argparse
import sys
import threading
import webbrowser

from app import Settings, create_app
from app.services.access_service import AccessControlService


def parse_args() -> argparse.Namespace:
    """Parse optional local CLI overrides on top of `.env` defaults."""
    defaults = Settings.from_env()
    parser = argparse.ArgumentParser(
        description="RGB Face Liveness & Biometric Office Access Control — Local Runner."
    )
    parser.add_argument("--host", type=str, default=defaults.host)
    parser.add_argument("--port", type=int, default=defaults.port)
    parser.add_argument("--camera", type=int, default=defaults.camera_index)
    parser.add_argument("--database-url", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=defaults.strict_threshold)
    parser.add_argument("--margin", type=float, default=defaults.top2_margin)
    parser.add_argument("--frame-skip", type=int, default=defaults.frame_skip)
    parser.add_argument("--min-sharpness", type=float, default=defaults.min_sharpness)
    parser.add_argument("--cooldown", type=float, default=defaults.cooldown_sec)
    parser.add_argument("--no-adaptive", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    return parser.parse_args()


def main() -> int:
    """Start the local threaded Flask server and open the dashboard URL."""
    args = parse_args()
    settings = Settings.from_env(
        host=args.host,
        port=args.port,
        camera_index=args.camera,
        database_url=args.database_url,
        strict_threshold=args.threshold,
        top2_margin=args.margin,
        frame_skip=args.frame_skip,
        min_sharpness=args.min_sharpness,
        cooldown_sec=args.cooldown,
        adaptive_learning=not args.no_adaptive,
    )

    flask_app = create_app(settings=settings, start_hardware=True)
    svc: AccessControlService = flask_app.extensions["access_service"]

    local_url = f"http://127.0.0.1:{settings.port}"
    print("=" * 70)
    print("  RGB Face Liveness & Biometric Office Access Control")
    print("=" * 70)
    print(f"  Local URL   : {local_url}")
    print(f"  Network URL : {svc.lan_url}")
    print(f"  Healthcheck : {local_url}/api/health")
    print(f"  SSE Stream  : {local_url}/api/stream")
    print(
        f"  Storage     : Zero-Photo SQLAlchemy ({svc.db.dialect_name}) | "
        f"Encryption={'ON' if svc.cipher.enabled else 'OFF'} | "
        f"AdminAuth={'ON' if settings.admin_api_key else 'OFF'}"
    )
    print(
        f"  Security    : cosine <= {settings.strict_threshold:.2f} | "
        f"top-2 gap >= {settings.top2_margin:.2f} | "
        f"per-person cooldown={settings.cooldown_sec:.1f}s\n"
    )

    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=[local_url]).start()

    try:
        flask_app.run(
            host=settings.host,
            port=settings.port,
            debug=False,
            threaded=True,
            use_reloader=False,
        )
    finally:
        svc.shutdown()

    return 0


if __name__ == "__main__":
    sys.exit(main())
