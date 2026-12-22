"""
Video streaming, real-time Server-Sent Events (SSE), camera power toggle,
and WebRTC frame analysis routes (`app/api/stream.py`).
"""

from __future__ import annotations

import json
from typing import Iterator

from flask import Blueprint, Response, current_app, jsonify, request

from app.services.access_service import (
    AccessControlService,
    decode_base64_image,
    decode_uploaded_file,
)

stream_bp = Blueprint("stream", __name__)


def _service() -> AccessControlService:
    return current_app.extensions["access_service"]


@stream_bp.get("/video_feed")
def video_feed():
    svc = _service()
    return Response(
        svc.stream_manager.iter_mjpeg_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@stream_bp.get("/api/stream")
def api_stream():
    """Server-Sent Events (`text/event-stream`) pushing real-time biometric verdicts."""
    svc = _service()
    broadcaster = svc.broadcaster

    def event_generator() -> Iterator[str]:
        last_version = -1
        while not broadcaster.is_closed:
            payload = svc.build_status_payload()
            yield f"data: {json.dumps(payload)}\n\n"
            last_version = broadcaster.wait_next(last_version, timeout=1.0)

    return Response(
        event_generator(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@stream_bp.get("/api/status")
def api_status():
    return jsonify(_service().build_status_payload())


@stream_bp.post("/api/camera/toggle")
def api_camera_toggle():
    """Power off (release webcam hardware) or restart the host webcam."""
    svc = _service()
    payload = request.get_json(silent=True)
    if payload is not None and not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Invalid JSON body."}), 400
    payload = payload or {}

    desired: bool | None = None
    if "enabled" in payload:
        if not isinstance(payload["enabled"], bool):
            return jsonify({"ok": False, "error": "'enabled' must be a boolean."}), 400
        desired = payload["enabled"]

    enabled, online, cam_idx = svc.stream_manager.toggle_power(desired)
    return jsonify(
        {
            "ok": True,
            "camera_enabled": enabled,
            "camera_online": online,
            "camera_index": cam_idx,
        }
    )


@stream_bp.post("/api/source_mode")
def api_source_mode():
    """Switch inference source between Host Webcam (`host`) and Browser WebRTC (`device`)."""
    svc = _service()
    payload = request.get_json(silent=True) or {}
    mode = str(payload.get("mode", "host")).strip().lower()
    if mode not in {"host", "device"}:
        return jsonify({"ok": False, "error": "Mode must be 'host' or 'device'."}), 400
    svc.stream_manager.set_inference_paused(mode == "device")
    svc.broadcaster.publish()
    return jsonify({"ok": True, "mode": mode})


@stream_bp.post("/api/analyze_frame")
def api_analyze_frame():
    """Verify a live camera frame posted from any mobile/desktop browser via WebRTC."""
    svc = _service()
    max_bytes = svc.settings.max_upload_mb * 1024 * 1024

    if "image" in request.files:
        frame, err = decode_uploaded_file(request.files["image"], max_bytes=max_bytes)
    else:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"ok": False, "error": "Expected JSON object or multipart image."}), 400
        frame, err = decode_base64_image(str(payload.get("image") or ""), max_bytes=max_bytes)

    if err or frame is None:
        return jsonify({"ok": False, "error": err or "Invalid image frame."}), 400

    return jsonify(svc.analyze_external_frame(frame))
