"""
Thin local runner (`app.py`) calling the `app.create_app()` Flask factory.

Launch:
    python app.py
"""

from __future__ import annotations

import argparse
import sys
import threading
import webbrowser
from pathlib import Path

from app import Settings, create_app
from app.services.access_service import AccessControlService


def parse_args() -> argparse.Namespace:
    defaults = Settings.from_env()
    parser = argparse.ArgumentParser(
        description="RGB Biometric Office Access Control — Flask Web Dashboard."
    )
    parser.add_argument("--host", type=str, default=defaults.host, help=f"Bind host (default: {defaults.host}).")
    parser.add_argument("--port", type=int, default=defaults.port, help=f"Bind port (default: {defaults.port}).")
    parser.add_argument("--camera", type=int, default=defaults.camera_index, help=f"Host webcam index (default: {defaults.camera_index}).")
    parser.add_argument("--db-dir", type=Path, default=defaults.db_dir, help="Registered faces directory.")
    parser.add_argument("--log-file", type=Path, default=defaults.log_file, help="Audit CSV log file path.")
    parser.add_argument("--database-url", type=str, default=None, help="Override DATABASE_URL (SQLite or PostgreSQL).")
    parser.add_argument("--threshold", type=float, default=defaults.strict_threshold, help=f"ArcFace cosine threshold (default: {defaults.strict_threshold}).")
    parser.add_argument("--margin", type=float, default=defaults.top2_margin, help=f"Top-2 twin separation margin (default: {defaults.top2_margin}).")
    parser.add_argument("--frame-skip", type=int, default=defaults.frame_skip, help=f"Async inference cadence (default: {defaults.frame_skip}).")
    parser.add_argument("--min-sharpness", type=float, default=defaults.min_sharpness, help=f"Minimum Laplacian variance (default: {defaults.min_sharpness}).")
    parser.add_argument("--cooldown", type=float, default=defaults.cooldown_sec, help=f"Per-person cooldown in seconds (default: {defaults.cooldown_sec}).")
    parser.add_argument("--no-adaptive", action="store_true", help="Disable Adaptive Template Learning.")
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = Settings.from_env(
        host=args.host,
        port=args.port,
        camera_index=args.camera,
        db_dir=args.db_dir,
        log_file=args.log_file,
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
    print("=" * 68)
    print("  RGB Biometric Office Access Control — Production Web Server")
    print("=" * 68)
    print(f"  Local URL   : {local_url}")
    print(f"  Network URL : {svc.lan_url}")
    print(f"  Healthcheck : {local_url}/api/health")
    print(f"  SSE Stream  : {local_url}/api/stream")
    print(f"  Database    : {svc.db.dialect_name} ({settings.device_node_id})")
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
