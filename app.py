"""
Enterprise Flask Web Application for RGB Webcam Office Access Control.

Key capabilities:
  - Dual Camera Modes: Host Server Webcam (`/video_feed` MJPEG with EMA +
    template box tracking and motion proximity standby) AND Cross-Device WebRTC
    Browser Camera (`/api/analyze_frame` & `/api/register_frame` for iPhone,
    iPad, Android, Mac, and Windows).
  - Real-Time Server-Sent Events (`GET /api/stream`) replacing HTTP polling for
    instant telemetry updates, live 15-second per-person cooldown countdowns,
    and immediate server-disconnect detection.
  - One-Click Camera Power Toggle (`POST /api/camera/toggle`) to release or
    re-open the host webcam hardware directly from the browser.
  - Binds to `0.0.0.0:5001` (avoiding macOS AirPlay port 5000 conflicts) and
    auto-opens http://127.0.0.1:5001 on startup.
"""

from __future__ import annotations

import argparse
import atexit
import base64
import json
import math
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request

from core.config import (
    ACCESS_LOG_PATH,
    ADAPTIVE_LEARNING_ENABLED,
    AUTHORIZED_FACES_DIR,
    COLOR_AMBER,
    COLOR_DARK,
    COLOR_SLATE,
    COLOR_WHITE,
    DEFAULT_CAMERA_INDEX,
    DEFAULT_HOST,
    DEFAULT_PORT,
    DETECTOR_BACKEND,
    DISTANCE_METRIC,
    FRAME_SKIP,
    IDLE_STANDBY_SEC,
    INFERENCE_HEIGHT,
    INFERENCE_WIDTH,
    JPEG_QUALITY,
    LOG_COOLDOWN_SEC,
    MIN_FACE_SHARPNESS,
    MODEL_NAME,
    MSG_CAMERA_OFF,
    MSG_MULTIPLE_PEOPLE,
    MSG_SETTLING,
    MSG_SPOOF_DETECTED,
    MSG_STANDBY,
    MSG_TWIN_MISMATCH,
    REQUIRED_ANGLES,
    STRICT_COSINE_THRESHOLD,
    TARGET_FPS,
    TOP2_MARGIN_THRESHOLD,
    WARMUP_FRAMES,
    AccessConfig,
)
from core.detector import (
    MotionWakeDetector,
    SmoothBoxTracker,
    draw_hud_overlay,
    open_webcam,
)
from core.recognizer import (
    AccessDecision,
    AsyncInferenceWorker,
    BiometricAccessEngine,
    list_registered_users,
    sanitize_person_name,
    validate_frame_for_registration,
)


# ---------------------------------------------------------------------------
# Helpers: LAN IP Detection, Image Decoding, SSE Broadcaster, Serialization
# ---------------------------------------------------------------------------
def get_local_lan_ip() -> str:
    """Detect the host machine's local Wi-Fi/LAN IP for mobile device access."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def decode_base64_image(data_url: str) -> np.ndarray | None:
    """Decode a base64 image string or `data:image/...;base64,...` URL into BGR."""
    if not data_url:
        return None
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    try:
        raw_bytes = base64.b64decode(encoded, validate=False)
    except Exception:
        return None
    if not raw_bytes:
        return None
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def decode_uploaded_file(file_storage) -> np.ndarray | None:
    """Decode a Flask multipart FileStorage upload into an OpenCV BGR array."""
    raw_bytes = file_storage.read()
    if not raw_bytes:
        return None
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _make_placeholder_jpeg(headline: str, subtitle: str) -> bytes:
    """Render a clean dark-slate placeholder JPEG when the webcam is off."""
    canvas = np.zeros((INFERENCE_HEIGHT, INFERENCE_WIDTH, 3), dtype=np.uint8)
    canvas[:] = COLOR_DARK
    (hw, _), _ = cv2.getTextSize(headline, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
    (sw, _), _ = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 1)
    cv2.putText(
        canvas,
        headline,
        (max(16, (INFERENCE_WIDTH - hw) // 2), 220),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        COLOR_WHITE,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        subtitle,
        (max(16, (INFERENCE_WIDTH - sw) // 2), 262),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        COLOR_SLATE,
        1,
        cv2.LINE_AA,
    )
    ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return buf.tobytes() if ok else b""


class TelemetryBroadcaster:
    """Lightweight thread-safe pub/sub signal driving instant SSE `/api/stream` pushes."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._version = 0
        self._closed = False

    def publish(self) -> None:
        with self._cond:
            self._version += 1
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._version += 1
            self._cond.notify_all()

    @property
    def is_closed(self) -> bool:
        with self._cond:
            return self._closed

    def wait_next(self, last_version: int, timeout: float = 1.0) -> int:
        with self._cond:
            if self._version == last_version and not self._closed:
                self._cond.wait(timeout=timeout)
            return self._version


def build_box_label(decision: AccessDecision, cooldown_sec: int) -> str:
    """Build a compact, non-clipping label for the face bounding-box badge."""
    if decision.granted and decision.matched_name:
        parts = [decision.matched_name]
        if decision.distance_score is not None:
            parts.append(f"cos {decision.distance_score:.2f}")
        if cooldown_sec > 0:
            parts.append(f"CD {cooldown_sec}s")
        return " | ".join(parts)
    if decision.status_text == MSG_SPOOF_DETECTED:
        return "SPOOF DETECTED"
    if decision.status_text == MSG_MULTIPLE_PEOPLE:
        return "MULTIPLE PEOPLE"
    if decision.status_text == MSG_TWIN_MISMATCH:
        if decision.distance_score is not None:
            return f"IMPOSTOR | cos {decision.distance_score:.2f}"
        return "IMPOSTOR / TWIN"
    return ""


def compute_live_cooldown_seconds(
    decision: AccessDecision, engine: BiometricAccessEngine
) -> int:
    """Return live integer seconds remaining on the recognized user's per-person cooldown."""
    if not decision.granted or not decision.matched_name:
        return 0
    if decision.cooldown_expires_at is not None:
        rem = max(0.0, decision.cooldown_expires_at - time.monotonic())
    else:
        rem = engine.audit_logger.cooldown_remaining(decision.matched_name)
    return int(math.ceil(rem)) if rem > 0.05 else 0


def serialize_decision(
    decision: AccessDecision,
    engine: BiometricAccessEngine,
    config: AccessConfig,
    fps: float,
    camera_index: int | None,
    camera_online: bool,
    camera_enabled: bool,
    users_count: int,
    recent_logs: list[dict[str, str]],
    lan_url: str,
    frame_size: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Convert an `AccessDecision` + live telemetry into a JSON payload for SSE/REST."""
    cooldown_rem = compute_live_cooldown_seconds(decision, engine)
    payload: dict[str, Any] = {
        "status": decision.status_text,
        "state": decision.state,
        "granted": decision.granted,
        "standby": decision.standby,
        "name": decision.matched_name,
        "distance_score": (
            round(decision.distance_score, 4)
            if decision.distance_score is not None
            else None
        ),
        "similarity_pct": decision.similarity_pct,
        "threshold": config.strict_threshold,
        "top2_margin": config.top2_margin,
        "liveness": decision.liveness_verdict,
        "antispoof_score": (
            round(decision.antispoof_score, 3)
            if decision.antispoof_score is not None
            else None
        ),
        "cooldown_remaining_sec": cooldown_rem,
        "cooldown_sec": config.cooldown_sec,
        "cooldown_active": cooldown_rem > 0,
        "adaptive_saved": decision.adaptive_saved,
        "adaptive_learning": config.adaptive_learning,
        "detail": decision.detail,
        "boxes": [list(b) for b in decision.boxes],
        "fps": round(fps, 1),
        "camera_index": camera_index,
        "camera_online": camera_online,
        "camera_enabled": camera_enabled,
        "registered_users_count": users_count,
        "lan_url": lan_url,
        "recent_logs": recent_logs,
    }
    if frame_size is not None:
        payload["frame_width"] = frame_size[0]
        payload["frame_height"] = frame_size[1]
    return payload


# ---------------------------------------------------------------------------
# Host Server Webcam Stream Manager (30+ FPS, Motion Standby, Power Toggle)
# ---------------------------------------------------------------------------
class HostCameraStreamManager:
    """
    Single-reader background webcam loop for Host Server Webcam mode.
    Includes:
      - Motion / Face Proximity Wake-Up (`MotionWakeDetector`) to pause heavy
        AI inference after 3s of idle stillness (~70% idle CPU savings)
      - Smooth 30+ FPS EMA + template box tracking with non-clipping overlays
      - Clean hardware power toggle (`power_off` / `power_on`) from the web UI
    """

    def __init__(
        self,
        engine: BiometricAccessEngine,
        worker: AsyncInferenceWorker,
        box_tracker: SmoothBoxTracker,
        broadcaster: TelemetryBroadcaster,
        preferred_camera: int = DEFAULT_CAMERA_INDEX,
        frame_skip: int = FRAME_SKIP,
    ) -> None:
        self._engine = engine
        self._worker = worker
        self._box_tracker = box_tracker
        self._broadcaster = broadcaster
        self._preferred_camera = preferred_camera
        self._frame_skip = max(1, frame_skip)
        self._motion_detector = MotionWakeDetector(idle_standby_sec=IDLE_STANDBY_SEC)

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._power_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None

        self._active_camera: int | None = None
        self._camera_online = False
        self._camera_enabled = False
        self._fps = float(TARGET_FPS)
        self._latest_raw_frame: np.ndarray | None = None
        self._latest_jpeg: bytes = _make_placeholder_jpeg(
            "WEBCAM IS OFF", "Initializing host camera..."
        )
        self._frame_seq = 0
        self._paused_for_device_mode = False

    def start(self) -> bool:
        """Open the host webcam (macOS default index 1 with [1, 0, 2] fallback)."""
        with self._power_lock:
            if self._camera_online and self._thread and self._thread.is_alive():
                return True

            cap, active_idx = open_webcam(self._preferred_camera)
            if cap is None:
                with self._cond:
                    self._camera_online = False
                    self._camera_enabled = False
                    self._active_camera = None
                    self._latest_raw_frame = None
                    self._latest_jpeg = _make_placeholder_jpeg(
                        "WEBCAM IS OFF",
                        "Host webcam unavailable — switch to Device Camera",
                    )
                    self._frame_seq += 1
                    self._cond.notify_all()
                self._broadcaster.publish()
                print(
                    f"Warning: Host webcam unavailable (tried index {self._preferred_camera}). "
                    "Device Browser Camera (WebRTC) mode remains available."
                )
                return False

            self._cap = cap
            self._stop_event.clear()
            self._motion_detector.reset()
            self._worker.set_decision(
                AccessDecision(
                    status_text=MSG_SETTLING,
                    state="warning",
                    color_bgr=COLOR_AMBER,
                    liveness_verdict="PENDING",
                    detail="Allowing webcam auto-exposure to settle...",
                )
            )
            self._worker.start()

            with self._cond:
                self._camera_online = True
                self._camera_enabled = True
                self._active_camera = active_idx
                self._cond.notify_all()

            self._thread = threading.Thread(
                target=self._capture_loop, name="HostWebcamLoop", daemon=True
            )
            self._thread.start()
            self._broadcaster.publish()
            print(f"Host webcam active on camera index {active_idx}.")
            return True

    def power_off(self) -> None:
        """Release the webcam hardware cleanly and show the WEBCAM IS OFF state."""
        with self._power_lock:
            self._stop_event.set()
            with self._cond:
                self._cond.notify_all()

            thread = self._thread
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)
            self._thread = None

            self._worker.stop()
            if self._cap is not None:
                self._cap.release()
                self._cap = None

            self._box_tracker.update_from_ai(
                np.zeros((INFERENCE_HEIGHT, INFERENCE_WIDTH, 3), dtype=np.uint8), []
            )
            self._worker.set_decision(
                AccessDecision(
                    status_text=MSG_CAMERA_OFF,
                    state="idle",
                    color_bgr=COLOR_SLATE,
                    liveness_verdict="OFFLINE",
                    detail="Camera powered off from dashboard — click Start Camera to resume",
                )
            )
            with self._cond:
                self._camera_online = False
                self._camera_enabled = False
                self._fps = 0.0
                self._latest_raw_frame = None
                self._latest_jpeg = _make_placeholder_jpeg(
                    "WEBCAM IS OFF", "Camera paused — click Start Camera to resume"
                )
                self._frame_seq += 1
                self._cond.notify_all()
            self._broadcaster.publish()

    def stop(self) -> None:
        """Shutdown hook called on process exit."""
        self.power_off()
        self._broadcaster.close()

    def toggle_power(
        self, desired_enabled: bool | None = None
    ) -> tuple[bool, bool, int | None]:
        """Toggle or explicitly set host webcam hardware power state."""
        target = (not self.camera_enabled) if desired_enabled is None else desired_enabled
        if target:
            self.start()
        else:
            self.power_off()
        return self.camera_enabled, self.camera_online, self.active_camera

    def set_inference_paused(self, paused: bool) -> None:
        """Pause host background inference when client uses Device Browser Camera."""
        with self._lock:
            self._paused_for_device_mode = paused

    @property
    def camera_online(self) -> bool:
        with self._lock:
            return self._camera_online

    @property
    def camera_enabled(self) -> bool:
        with self._lock:
            return self._camera_enabled

    @property
    def active_camera(self) -> int | None:
        with self._lock:
            return self._active_camera

    @property
    def fps(self) -> float:
        with self._lock:
            return self._fps

    def get_latest_raw_frame(self) -> np.ndarray | None:
        with self._lock:
            if self._latest_raw_frame is None:
                return None
            return self._latest_raw_frame.copy()

    def iter_mjpeg_frames(self) -> Iterator[bytes]:
        """Yield MJPEG multipart chunks for `/video_feed` clients."""
        last_seq = -1
        while not self._broadcaster.is_closed:
            with self._cond:
                if self._frame_seq == last_seq and self._camera_online:
                    self._cond.wait(timeout=0.25)
                jpeg = self._latest_jpeg
                last_seq = self._frame_seq
                online = self._camera_online

            if jpeg:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                )
            if not online:
                time.sleep(0.35)

    def _capture_loop(self) -> None:
        frame_count = 0
        fps_counter = 0
        fps_timer = time.monotonic()

        while not self._stop_event.is_set() and self._cap is not None:
            ret, frame = self._cap.read()
            if not ret or frame is None:
                time.sleep(0.02)
                continue

            frame_count += 1
            fps_counter += 1
            now = time.monotonic()

            with self._lock:
                paused_for_device = self._paused_for_device_mode

            decision = self._worker.latest_decision
            has_active_face = bool(decision.boxes)

            # Skip auto-exposure settling frames, then gate AI via motion wake-up
            if not paused_for_device and frame_count > WARMUP_FRAMES:
                should_run_ai, just_woke, _ = self._motion_detector.observe(
                    frame, has_active_face=has_active_face, now=now
                )
                if not should_run_ai:
                    if not decision.standby:
                        self._box_tracker.update_from_ai(frame, [], now=now)
                        self._worker.set_decision(
                            AccessDecision(
                                status_text=MSG_STANDBY,
                                state="idle",
                                color_bgr=COLOR_SLATE,
                                liveness_verdict="STANDBY",
                                detail="Low-CPU proximity standby — step into view to wake",
                                standby=True,
                            )
                        )
                        decision = self._worker.latest_decision
                else:
                    active_frame = frame_count - WARMUP_FRAMES
                    if (
                        just_woke
                        or active_frame == 1
                        or (active_frame % self._frame_skip == 0)
                    ):
                        self._worker.submit(frame)

            elapsed = now - fps_timer
            if elapsed >= 0.5:
                current_fps = fps_counter / elapsed
                fps_counter = 0
                fps_timer = now
            else:
                current_fps = self._fps

            smooth_boxes = self._box_tracker.track_frame(frame, now=now)
            cooldown_rem = compute_live_cooldown_seconds(decision, self._engine)
            box_label = build_box_label(decision, cooldown_rem)

            annotated = frame.copy()
            draw_hud_overlay(
                annotated,
                boxes=smooth_boxes,
                status_text=decision.status_text,
                color_bgr=decision.color_bgr,
                detail=decision.detail,
                fps=current_fps,
                box_label=box_label,
            )
            ok, encoded = cv2.imencode(
                ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )

            with self._cond:
                self._latest_raw_frame = frame
                self._fps = current_fps
                if ok:
                    self._latest_jpeg = encoded.tobytes()
                    self._frame_seq += 1
                    self._cond.notify_all()


# ---------------------------------------------------------------------------
# Flask Application Factory
# ---------------------------------------------------------------------------
def create_app(
    config: AccessConfig | None = None,
    start_hardware: bool = True,
) -> Flask:
    """Create and configure the Flask RGB Biometric Access Control web app."""
    cfg = config or AccessConfig()
    base_dir = Path(__file__).resolve().parent
    app = Flask(
        __name__,
        template_folder=str(base_dir / "templates"),
        static_folder=str(base_dir / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = 24 * 1024 * 1024

    cfg.db_dir.mkdir(parents=True, exist_ok=True)
    lan_ip = get_local_lan_ip()
    lan_url = f"http://{lan_ip}:{cfg.port}"

    broadcaster = TelemetryBroadcaster()
    engine = BiometricAccessEngine(cfg)
    box_tracker = SmoothBoxTracker()
    worker = AsyncInferenceWorker(
        engine=engine,
        box_tracker=box_tracker,
        on_update=lambda _decision: broadcaster.publish(),
    )
    stream_manager = HostCameraStreamManager(
        engine=engine,
        worker=worker,
        box_tracker=box_tracker,
        broadcaster=broadcaster,
        preferred_camera=cfg.camera_index,
        frame_skip=cfg.frame_skip,
    )

    if start_hardware:
        engine.preload_models()
        stream_manager.start()
        atexit.register(stream_manager.stop)

    app.extensions["access_control"] = {
        "config": cfg,
        "engine": engine,
        "box_tracker": box_tracker,
        "worker": worker,
        "stream_manager": stream_manager,
        "broadcaster": broadcaster,
        "lan_url": lan_url,
    }

    def _build_status_payload() -> dict[str, Any]:
        decision = worker.latest_decision
        users = list_registered_users(cfg.db_dir)
        logs = engine.audit_logger.read_recent(limit=50)
        return serialize_decision(
            decision=decision,
            engine=engine,
            config=cfg,
            fps=stream_manager.fps,
            camera_index=stream_manager.active_camera,
            camera_online=stream_manager.camera_online,
            camera_enabled=stream_manager.camera_enabled,
            users_count=len(users),
            recent_logs=logs,
            lan_url=lan_url,
        )

    # ------------------------------------------------------------------
    # Dashboard & Live MJPEG Video Stream
    # ------------------------------------------------------------------
    @app.get("/")
    def index():
        return render_template(
            "index.html",
            threshold=cfg.strict_threshold,
            top2_margin=cfg.top2_margin,
            frame_skip=cfg.frame_skip,
            cooldown=cfg.cooldown_sec,
            adaptive_learning=cfg.adaptive_learning,
            adaptive_max_templates=cfg.adaptive_max_templates,
            lan_url=lan_url,
            port=cfg.port,
        )

    @app.get("/video_feed")
    def video_feed():
        return Response(
            stream_manager.iter_mjpeg_frames(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0",
            },
        )

    # ------------------------------------------------------------------
    # Real-Time Server-Sent Events (SSE) Stream (/api/stream)
    # ------------------------------------------------------------------
    @app.get("/api/stream")
    def api_stream():
        """
        Native Server-Sent Events stream pushing real-time biometric verdicts,
        live 15-second cooldown countdowns, and audit log updates to browsers.
        """

        def event_generator() -> Iterator[str]:
            last_version = -1
            while not broadcaster.is_closed:
                payload = _build_status_payload()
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

    # ------------------------------------------------------------------
    # REST Status, Camera Power Toggle, Users & CSV Export
    # ------------------------------------------------------------------
    @app.get("/api/status")
    def api_status():
        return jsonify(_build_status_payload())

    @app.post("/api/camera/toggle")
    def api_camera_toggle():
        """Power off (release webcam hardware) or restart the host webcam."""
        payload = request.get_json(silent=True) or {}
        desired: bool | None = None
        if "enabled" in payload:
            desired = bool(payload["enabled"])

        enabled, online, cam_idx = stream_manager.toggle_power(desired)
        return jsonify(
            {
                "ok": True,
                "camera_enabled": enabled,
                "camera_online": online,
                "camera_index": cam_idx,
            }
        )

    @app.post("/api/source_mode")
    def api_source_mode():
        """Pause or resume host-webcam AI when switching to Device Browser Camera."""
        payload = request.get_json(silent=True) or {}
        mode = str(payload.get("mode", "host")).strip().lower()
        stream_manager.set_inference_paused(mode == "device")
        broadcaster.publish()
        return jsonify({"ok": True, "mode": mode})

    @app.get("/api/users")
    def api_users():
        users = list_registered_users(cfg.db_dir)
        return jsonify({"users": users, "count": len(users)})

    @app.get("/api/logs/download")
    def api_logs_download():
        csv_text = engine.audit_logger.export_csv_text()
        return Response(
            csv_text,
            mimetype="text/csv",
            headers={
                "Content-Disposition": 'attachment; filename="access_log.csv"',
                "Cache-Control": "no-cache",
            },
        )

    # ------------------------------------------------------------------
    # Cross-Device WebRTC Frame Analysis API (/api/analyze_frame)
    # ------------------------------------------------------------------
    @app.post("/api/analyze_frame")
    def api_analyze_frame():
        frame: np.ndarray | None = None
        if "image" in request.files:
            frame = decode_uploaded_file(request.files["image"])
        else:
            payload = request.get_json(silent=True) or {}
            frame = decode_base64_image(str(payload.get("image") or ""))

        if frame is None:
            return jsonify({"ok": False, "error": "Invalid or missing image frame."}), 400

        h, w = frame.shape[:2]
        decision = engine.evaluate_frame(frame, log_if_granted=True)
        worker.set_decision(decision)

        users = list_registered_users(cfg.db_dir)
        logs = engine.audit_logger.read_recent(limit=50)
        body = serialize_decision(
            decision=decision,
            engine=engine,
            config=cfg,
            fps=TARGET_FPS,
            camera_index=stream_manager.active_camera,
            camera_online=True,
            camera_enabled=True,
            users_count=len(users),
            recent_logs=logs,
            lan_url=lan_url,
            frame_size=(w, h),
        )
        body["ok"] = True
        return jsonify(body)

    # ------------------------------------------------------------------
    # Shared Single-Angle Enrollment Helper
    # ------------------------------------------------------------------
    def _save_validated_angle(
        person_name: str,
        angle: str,
        frame: np.ndarray,
        check_liveness: bool,
        finalize: bool = False,
    ) -> tuple[dict[str, Any], int]:
        if angle not in REQUIRED_ANGLES:
            return (
                {
                    "ok": False,
                    "error": f"Invalid angle '{angle}'. Expected one of {list(REQUIRED_ANGLES)}.",
                },
                400,
            )

        person_dir = cfg.db_dir / person_name
        with engine.model_lock:
            is_valid, msg, _ = validate_frame_for_registration(
                frame, check_liveness=check_liveness
            )
            if not is_valid:
                return {"ok": False, "error": msg, "angle": angle}, 400

            person_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(person_dir / f"{angle}.jpg"), frame)

            captured = [
                a for a in REQUIRED_ANGLES if (person_dir / f"{a}.jpg").exists()
            ]
            remaining = [a for a in REQUIRED_ANGLES if a not in captured]
            complete = len(remaining) == 0

        if complete or finalize:
            engine.refresh_database()
            broadcaster.publish()

        display = person_name.replace("_", " ")
        return (
            {
                "ok": True,
                "name": display,
                "folder": person_name,
                "angle": angle,
                "captured_angles": captured,
                "remaining_angles": remaining,
                "complete": complete,
                "message": (
                    f"Enrollment complete for '{display}' — CLAHE ArcFace gallery updated!"
                    if complete
                    else f"Captured '{angle}' angle ({len(captured)}/3). Next: {', '.join(remaining)}."
                ),
            },
            201 if complete else 200,
        )

    # ------------------------------------------------------------------
    # WebRTC Device Camera Enrollment Endpoint (/api/register_frame)
    # ------------------------------------------------------------------
    @app.post("/api/register_frame")
    def api_register_frame():
        payload = request.get_json(silent=True) or {}
        raw_name = str(
            request.form.get("name") or payload.get("name") or ""
        ).strip()
        person_name = sanitize_person_name(raw_name)
        if not person_name:
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": "Please enter a valid employee name (letters or numbers).",
                    }
                ),
                400,
            )

        angle = str(
            request.form.get("angle") or payload.get("angle") or ""
        ).strip().lower()
        finalize = bool(payload.get("finalize", False))

        check_liveness_raw = request.form.get(
            "check_liveness", payload.get("check_liveness", True)
        )
        check_liveness = (
            check_liveness_raw
            if isinstance(check_liveness_raw, bool)
            else str(check_liveness_raw).lower() != "false"
        )

        frame: np.ndarray | None = None
        if "image" in request.files:
            frame = decode_uploaded_file(request.files["image"])
        else:
            frame = decode_base64_image(str(payload.get("image") or ""))

        if frame is None:
            return jsonify({"ok": False, "error": "Missing or invalid camera frame."}), 400

        body, status_code = _save_validated_angle(
            person_name=person_name,
            angle=angle,
            frame=frame,
            check_liveness=check_liveness,
            finalize=finalize,
        )
        return jsonify(body), status_code

    # ------------------------------------------------------------------
    # Host Camera / 3-Photo Upload Enrollment Endpoint (/api/register)
    # ------------------------------------------------------------------
    @app.post("/api/register")
    def api_register():
        payload = request.get_json(silent=True) or {}
        raw_name = str(
            request.form.get("name") or payload.get("name") or ""
        ).strip()
        person_name = sanitize_person_name(raw_name)
        if not person_name:
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": "Please provide a valid name containing letters or numbers.",
                    }
                ),
                400,
            )

        has_files = any(
            k in request.files for k in ("front", "left", "right", "images")
        )

        # Mode 1: Upload 3 photos
        if has_files:
            angle_frames: dict[str, np.ndarray] = {}
            if all(angle in request.files for angle in REQUIRED_ANGLES):
                for angle in REQUIRED_ANGLES:
                    decoded = decode_uploaded_file(request.files[angle])
                    if decoded is None:
                        return (
                            jsonify(
                                {
                                    "ok": False,
                                    "error": f"Could not decode uploaded '{angle}' image.",
                                }
                            ),
                            400,
                        )
                    angle_frames[angle] = decoded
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
                    decoded = decode_uploaded_file(fobj)
                    if decoded is None:
                        return (
                            jsonify(
                                {
                                    "ok": False,
                                    "error": f"Could not decode uploaded '{angle}' image.",
                                }
                            ),
                            400,
                        )
                    angle_frames[angle] = decoded

            check_liveness = (
                str(request.form.get("check_liveness", "false")).lower() == "true"
            )
            person_dir = cfg.db_dir / person_name
            with engine.model_lock:
                for angle, img in angle_frames.items():
                    is_valid, msg, _ = validate_frame_for_registration(
                        img, check_liveness=check_liveness
                    )
                    if not is_valid:
                        return (
                            jsonify(
                                {
                                    "ok": False,
                                    "error": f"'{angle}' photo rejected: {msg}",
                                }
                            ),
                            400,
                        )
                person_dir.mkdir(parents=True, exist_ok=True)
                for angle, img in angle_frames.items():
                    cv2.imwrite(str(person_dir / f"{angle}.jpg"), img)

            engine.refresh_database()
            broadcaster.publish()
            display = person_name.replace("_", " ")
            return (
                jsonify(
                    {
                        "ok": True,
                        "name": display,
                        "folder": person_name,
                        "captured_angles": list(REQUIRED_ANGLES),
                        "complete": True,
                        "message": f"Registered '{display}' (3 uploaded photos) and refreshed gallery.",
                    }
                ),
                201,
            )

        # Mode 2 & 3: Host webcam capture
        mode = str(
            request.form.get("mode") or payload.get("mode") or "capture"
        ).strip().lower()
        check_liveness_raw = request.form.get(
            "check_liveness", payload.get("check_liveness", True)
        )
        check_liveness = (
            check_liveness_raw
            if isinstance(check_liveness_raw, bool)
            else str(check_liveness_raw).lower() != "false"
        )

        if mode == "capture_angle":
            angle = str(
                request.form.get("angle") or payload.get("angle") or ""
            ).strip().lower()
            frame = stream_manager.get_latest_raw_frame()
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
            body, status_code = _save_validated_angle(
                person_name=person_name,
                angle=angle,
                frame=frame,
                check_liveness=check_liveness,
                finalize=bool(payload.get("finalize", False)),
            )
            return jsonify(body), status_code

        try:
            delay_sec = max(
                0.0,
                min(3.0, float(request.form.get("delay", payload.get("delay", 0.8)))),
            )
        except (TypeError, ValueError):
            delay_sec = 0.8

        captured_frames: dict[str, np.ndarray] = {}
        for idx, angle in enumerate(REQUIRED_ANGLES):
            if idx > 0 and delay_sec > 0:
                time.sleep(delay_sec)
            frame = stream_manager.get_latest_raw_frame()
            if frame is None:
                return (
                    jsonify(
                        {
                            "ok": False,
                            "error": "Host webcam is off or unavailable.",
                        }
                    ),
                    503,
                )
            with engine.model_lock:
                is_valid, msg, _ = validate_frame_for_registration(
                    frame, check_liveness=check_liveness
                )
            if not is_valid:
                return (
                    jsonify(
                        {
                            "ok": False,
                            "error": f"Capture failed on '{angle}' angle: {msg}",
                        }
                    ),
                    400,
                )
            captured_frames[angle] = frame

        person_dir = cfg.db_dir / person_name
        with engine.model_lock:
            person_dir.mkdir(parents=True, exist_ok=True)
            for angle, img in captured_frames.items():
                cv2.imwrite(str(person_dir / f"{angle}.jpg"), img)

        engine.refresh_database()
        broadcaster.publish()
        display = person_name.replace("_", " ")
        return (
            jsonify(
                {
                    "ok": True,
                    "name": display,
                    "folder": person_name,
                    "captured_angles": list(REQUIRED_ANGLES),
                    "complete": True,
                    "message": f"Enrolled '{display}' (3 live angles) and refreshed gallery.",
                }
            ),
            201,
        )

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enterprise Flask Web Application for RGB Webcam Office Access Control."
    )
    parser.add_argument(
        "--host",
        type=str,
        default=DEFAULT_HOST,
        help=f"Host interface to bind (default: {DEFAULT_HOST} for LAN/mobile access).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Server port (default: {DEFAULT_PORT}, avoids macOS AirPlay port 5000).",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=DEFAULT_CAMERA_INDEX,
        help=(
            f"Preferred host webcam index (default: {DEFAULT_CAMERA_INDEX} on macOS; "
            "auto-falls back across [1, 0, 2])."
        ),
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=AUTHORIZED_FACES_DIR,
        help="Directory storing registered faces (default: authorized_faces).",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=ACCESS_LOG_PATH,
        help="CSV file path for audit logs (default: access_log.csv).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=STRICT_COSINE_THRESHOLD,
        help=f"ArcFace CLAHE cosine threshold (default: {STRICT_COSINE_THRESHOLD}).",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=TOP2_MARGIN_THRESHOLD,
        help=f"Minimum gap between top-2 distinct identities (default: {TOP2_MARGIN_THRESHOLD}).",
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=FRAME_SKIP,
        help=f"Run async DeepFace check every N frames (default: {FRAME_SKIP}).",
    )
    parser.add_argument(
        "--min-sharpness",
        type=float,
        default=MIN_FACE_SHARPNESS,
        help=f"Minimum Laplacian variance on face crop (default: {MIN_FACE_SHARPNESS}).",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=LOG_COOLDOWN_SEC,
        help=f"Per-person seconds before re-logging the same user (default: {LOG_COOLDOWN_SEC}).",
    )
    parser.add_argument(
        "--no-adaptive",
        action="store_true",
        help="Disable automatic Adaptive Template Learning.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the browser tab on startup.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = AccessConfig(
        db_dir=args.db_dir,
        log_file=args.log_file,
        camera_index=args.camera,
        strict_threshold=args.threshold,
        top2_margin=args.margin,
        frame_skip=args.frame_skip,
        min_sharpness=args.min_sharpness,
        cooldown_sec=args.cooldown,
        adaptive_learning=not args.no_adaptive and ADAPTIVE_LEARNING_ENABLED,
        host=args.host,
        port=args.port,
    )

    local_url = f"http://127.0.0.1:{cfg.port}"
    lan_url = f"http://{get_local_lan_ip()}:{cfg.port}"

    print("=" * 68)
    print("  RGB Webcam Office Access Control — Enterprise Web Dashboard")
    print("=" * 68)
    print(f"  Local URL   : {local_url}")
    print(f"  Network URL : {lan_url}  (open on iPhone/iPad/Android on same Wi-Fi)")
    print(f"  SSE Stream  : {local_url}/api/stream")
    print(f"  Database    : {cfg.db_dir.resolve()}")
    print(f"  Audit Log   : {cfg.log_file.resolve()}")
    print(
        f"  Models      : {DETECTOR_BACKEND} + MiniFASNet + {MODEL_NAME} "
        f"(CLAHE {DISTANCE_METRIC})"
    )
    print(
        f"  Security    : cosine <= {cfg.strict_threshold:.2f} | "
        f"top-2 gap >= {cfg.top2_margin:.2f} | "
        f"per-person cooldown={cfg.cooldown_sec:.1f}s | "
        f"adaptive={'ON' if cfg.adaptive_learning else 'OFF'}"
    )
    print(
        f"  Efficiency  : Motion standby after {IDLE_STANDBY_SEC:.0f}s | "
        f"30+ FPS EMA tracking | async AI every {cfg.frame_skip} frames\n"
    )

    app = create_app(config=cfg, start_hardware=True)
    stream_manager: HostCameraStreamManager = app.extensions["access_control"][
        "stream_manager"
    ]

    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=[local_url]).start()

    try:
        app.run(
            host=cfg.host,
            port=cfg.port,
            debug=False,
            threaded=True,
            use_reloader=False,
        )
    finally:
        stream_manager.stop()

    return 0


if __name__ == "__main__":
    sys.exit(main())
