"""
Module Purpose:
    Real-time video and telemetry blueprint serving the host MJPEG stream
    (`/video_feed`), Server-Sent Events telemetry (`/api/stream`), snapshot
    status (`/api/status`), camera hardware toggle (`/api/camera/toggle`),
    source-mode selector (`/api/source_mode`), and WebRTC frame analysis
    (`/api/analyze_frame`).

Invoked By:
    Registered as `stream_bp` by `app/__init__.py`.

Dependencies & Data Flow:
    Streams annotated JPEG chunks and SSE JSON events from `AccessControlService`
    and forwards inbound WebRTC frames strictly in RAM to `analyze_external_frame`.

Configurable Parameters:
    `MAX_UPLOAD_MB`, `FRAME_SKIP`, `IDLE_STANDBY_SEC`, `COOLDOWN_SEC`.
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
    """Stream host webcam MJPEG frames with EMA-smoothed bounding boxes."""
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
    """Push real-time biometric verdicts, live cooldown countdowns, and audit logs over SSE."""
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
    """Return a single JSON snapshot of live biometric telemetry and recent audit logs."""
    return jsonify(_service().build_status_payload())


@stream_bp.post("/api/camera/toggle")
def api_camera_toggle():
    """Release or re-open host webcam hardware cleanly from the web dashboard."""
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
    """Toggle inference source between Host Server Webcam (`host`) and Browser WebRTC (`device`)."""
    svc = _service()
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Invalid JSON body."}), 400
    mode = str(payload.get("mode", "host")).strip().lower()
    if mode not in {"host", "device"}:
        return jsonify({"ok": False, "error": "Mode must be 'host' or 'device'."}), 400
    svc.stream_manager.set_inference_paused(mode == "device")
    svc.broadcaster.publish()
    return jsonify({"ok": True, "mode": mode})


@stream_bp.post("/api/analyze_frame")
def api_analyze_frame():
    """Analyze a single WebRTC device-camera frame in RAM and return biometric verdict."""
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
