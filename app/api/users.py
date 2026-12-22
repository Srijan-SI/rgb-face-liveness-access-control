"""
Enrollment, user management, and CSV audit log download routes (`app/api/users.py`).
"""

from __future__ import annotations

import time

from flask import Blueprint, Response, current_app, jsonify, request

from app.config import REQUIRED_ANGLES
from app.ml.recognizer import validate_and_sanitize_name
from app.services.access_service import (
    AccessControlService,
    decode_base64_image,
    decode_uploaded_file,
)

users_bp = Blueprint("users", __name__)


def _service() -> AccessControlService:
    return current_app.extensions["access_service"]


@users_bp.get("/api/users")
def api_users():
    users = _service().list_users()
    return jsonify({"users": users, "count": len(users)})


@users_bp.get("/api/logs/download")
def api_logs_download():
    csv_text = _service().export_logs_csv()
    return Response(
        csv_text,
        mimetype="text/csv",
        headers={
            "Content-Disposition": 'attachment; filename="access_log.csv"',
            "Cache-Control": "no-cache",
        },
    )


@users_bp.post("/api/register_frame")
def api_register_frame():
    """Enroll a single angle (`front`, `left`, `right`) from a WebRTC browser camera."""
    svc = _service()
    max_bytes = svc.settings.max_upload_mb * 1024 * 1024

    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Invalid JSON body."}), 400

    raw_name = str(request.form.get("name") or payload.get("name") or "")
    angle = str(request.form.get("angle") or payload.get("angle") or "").strip().lower()
    finalize = bool(payload.get("finalize", False))

    check_liveness_raw = request.form.get(
        "check_liveness", payload.get("check_liveness", True)
    )
    check_liveness = (
        check_liveness_raw
        if isinstance(check_liveness_raw, bool)
        else str(check_liveness_raw).lower() != "false"
    )

    if "image" in request.files:
        frame, err = decode_uploaded_file(request.files["image"], max_bytes=max_bytes)
    else:
        frame, err = decode_base64_image(str(payload.get("image") or ""), max_bytes=max_bytes)

    if err or frame is None:
        return jsonify({"ok": False, "error": err or "Missing or invalid camera frame."}), 400

    body, code = svc.enroll_single_angle(
        raw_name=raw_name,
        angle=angle,
        frame=frame,
        check_liveness=check_liveness,
        finalize=finalize,
    )
    return jsonify(body), code


@users_bp.post("/api/register")
def api_register():
    """
    Enroll an authorized employee via:
      1. Multipart upload of 3 photos (`front`, `left`, `right` or 3 `images`)
      2. Single-angle host camera capture (`mode="capture_angle"`, `angle=...`)
      3. Automatic 3-angle host camera capture (`mode="capture"`)
    """
    svc = _service()
    max_bytes = svc.settings.max_upload_mb * 1024 * 1024

    payload = request.get_json(silent=True)
    if payload is not None and not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Invalid JSON body."}), 400
    payload = payload or {}

    raw_name = str(request.form.get("name") or payload.get("name") or "")
    folder_name, name_err = validate_and_sanitize_name(raw_name)
    if name_err or not folder_name:
        return jsonify({"ok": False, "error": name_err or "Invalid employee name."}), 400

    has_files = any(k in request.files for k in ("front", "left", "right", "images"))

    # Mode 1: Multipart upload of 3 images
    if has_files:
        angle_frames = {}
        if all(angle in request.files for angle in REQUIRED_ANGLES):
            for angle in REQUIRED_ANGLES:
                img, err = decode_uploaded_file(request.files[angle], max_bytes=max_bytes)
                if err or img is None:
                    return jsonify({"ok": False, "error": f"'{angle}' image invalid: {err}"}), 400
                angle_frames[angle] = img
        else:
            uploaded_list = request.files.getlist("images")
            if len(uploaded_list) != len(REQUIRED_ANGLES):
                return (
                    jsonify(
                        {
                            "ok": False,
                            "error": "Please upload 3 images: front, left, and right.",
                        }
                    ),
                    400,
                )
            for angle, fobj in zip(REQUIRED_ANGLES, uploaded_list):
                img, err = decode_uploaded_file(fobj, max_bytes=max_bytes)
                if err or img is None:
                    return jsonify({"ok": False, "error": f"'{angle}' image invalid: {err}"}), 400
                angle_frames[angle] = img

        check_liveness = str(request.form.get("check_liveness", "false")).lower() == "true"
        body, code = svc.enroll_three_images(
            raw_name=raw_name,
            angle_frames=angle_frames,
            check_liveness=check_liveness,
        )
        return jsonify(body), code

    # Mode 2 & 3: Host server webcam capture
    mode = str(request.form.get("mode") or payload.get("mode") or "capture").strip().lower()
    check_liveness_raw = request.form.get(
        "check_liveness", payload.get("check_liveness", True)
    )
    check_liveness = (
        check_liveness_raw
        if isinstance(check_liveness_raw, bool)
        else str(check_liveness_raw).lower() != "false"
    )

    if mode == "capture_angle":
        angle = str(request.form.get("angle") or payload.get("angle") or "").strip().lower()
        frame = svc.stream_manager.get_latest_raw_frame()
        if frame is None:
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": "Host webcam is off or unavailable. Start the camera, switch to Device Camera, or upload 3 photos.",
                    }
                ),
                503,
            )
        body, code = svc.enroll_single_angle(
            raw_name=raw_name,
            angle=angle,
            frame=frame,
            check_liveness=check_liveness,
            finalize=bool(payload.get("finalize", False)),
        )
        return jsonify(body), code

    if mode != "capture":
        return jsonify({"ok": False, "error": f"Unsupported registration mode '{mode}'."}), 400

    try:
        delay_sec = max(0.0, min(3.0, float(request.form.get("delay", payload.get("delay", 0.8)))))
    except (TypeError, ValueError):
        delay_sec = 0.8

    captured = {}
    for idx, angle in enumerate(REQUIRED_ANGLES):
        if idx > 0 and delay_sec > 0:
            time.sleep(delay_sec)
        frame = svc.stream_manager.get_latest_raw_frame()
        if frame is None:
            return jsonify({"ok": False, "error": "Host webcam is off or unavailable."}), 503
        captured[angle] = frame

    body, code = svc.enroll_three_images(
        raw_name=raw_name,
        angle_frames=captured,
        check_liveness=check_liveness,
    )
    return jsonify(body), code
