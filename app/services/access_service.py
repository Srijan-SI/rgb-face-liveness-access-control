"""
Business logic service layer (`app/services/access_service.py`).

Cleanly separates Flask API blueprints from the SQLAlchemy persistence layer,
CSV audit mirror, ML biometric pipeline, host camera streaming manager, and
real-time Server-Sent Events broadcaster.
"""

from __future__ import annotations

import base64
import csv
import json
import math
import socket
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
from sqlalchemy import desc, select

from app.config import (
    COLOR_AMBER,
    COLOR_DARK,
    COLOR_SLATE,
    COLOR_WHITE,
    JPEG_QUALITY,
    MSG_CAMERA_OFF,
    MSG_MULTIPLE_PEOPLE,
    MSG_SETTLING,
    MSG_SPOOF_DETECTED,
    MSG_STANDBY,
    MSG_TWIN_MISMATCH,
    REQUIRED_ANGLES,
    Settings,
)
from app.db.database import DatabaseManager
from app.db.models import AccessLog, DeviceNode, FaceEmbedding, User, utc_now
from app.ml.detector import (
    MotionWakeDetector,
    SmoothBoxTracker,
    draw_hud_overlay,
    open_webcam,
)
from app.ml.model_registry import get_manifest_status
from app.ml.pipeline import AccessDecision, AsyncInferenceWorker, BiometricPipeline
from app.ml.recognizer import (
    TemplateRecord,
    folder_to_display_name,
    list_registered_users,
    validate_and_sanitize_name,
    validate_frame_for_registration,
)

CSV_COLUMNS = ("timestamp", "name", "distance_score", "status")


def get_local_lan_ip() -> str:
    """Detect the host's local Wi-Fi/LAN IP address for cross-device URLs."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def decode_base64_image(data_url: str, max_bytes: int) -> tuple[np.ndarray | None, str | None]:
    """Safely decode a base64 / data-URL image with strict size & corruption checks."""
    if not isinstance(data_url, str) or not data_url.strip():
        return None, "Missing image payload."
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    # Base64 expands bytes by ~4/3
    if len(encoded) > int(max_bytes * 1.4):
        return None, "Image payload exceeds maximum allowed size."
    try:
        raw_bytes = base64.b64decode(encoded, validate=True)
    except Exception:
        return None, "Malformed base64 image payload."
    if not raw_bytes or len(raw_bytes) > max_bytes:
        return None, "Empty or oversized image payload."
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None, "Corrupted or unsupported image data."
    return img, None


def decode_uploaded_file(file_storage, max_bytes: int) -> tuple[np.ndarray | None, str | None]:
    """Safely decode a multipart FileStorage image with size & corruption checks."""
    if file_storage is None:
        return None, "Missing uploaded image file."
    raw_bytes = file_storage.read(max_bytes + 1)
    if not raw_bytes:
        return None, "Uploaded image file is empty."
    if len(raw_bytes) > max_bytes:
        return None, "Uploaded image exceeds maximum allowed size."
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None, "Uploaded file is not a valid image."
    return img, None


def _make_placeholder_jpeg(headline: str, subtitle: str, width: int, height: int) -> bytes:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:] = COLOR_DARK
    (hw, _), _ = cv2.getTextSize(headline, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
    (sw, _), _ = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.putText(
        canvas,
        headline,
        (max(16, (width - hw) // 2), height // 2 - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        COLOR_WHITE,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        subtitle,
        (max(16, (width - sw) // 2), height // 2 + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        COLOR_SLATE,
        1,
        cv2.LINE_AA,
    )
    ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return buf.tobytes() if ok else b""


class TelemetryBroadcaster:
    """Thread-safe pub/sub condition driving instant SSE `/api/stream` events."""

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


class HostCameraStreamManager:
    """
    Single-reader background webcam loop for Host Server Webcam mode with
    low-CPU motion standby, EMA + template tracking, and one-click power toggle.
    """

    def __init__(
        self,
        settings: Settings,
        pipeline: BiometricPipeline,
        worker: AsyncInferenceWorker,
        box_tracker: SmoothBoxTracker,
        broadcaster: TelemetryBroadcaster,
        on_device_status: Any = None,
    ) -> None:
        self._settings = settings
        self._pipeline = pipeline
        self._worker = worker
        self._box_tracker = box_tracker
        self._broadcaster = broadcaster
        self._on_device_status = on_device_status
        self._motion_detector = MotionWakeDetector(
            diff_threshold=settings.motion_diff_threshold,
            min_motion_ratio=settings.motion_min_ratio,
            idle_standby_sec=settings.idle_standby_sec,
        )

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._power_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None

        self._active_camera: int | None = None
        self._camera_online = False
        self._camera_enabled = False
        self._fps = float(settings.target_fps)
        self._latest_raw_frame: np.ndarray | None = None
        self._latest_jpeg: bytes = _make_placeholder_jpeg(
            "WEBCAM IS OFF",
            "Initializing host camera...",
            settings.inference_width,
            settings.inference_height,
        )
        self._frame_seq = 0
        self._paused_for_device_mode = False

    def start(self) -> bool:
        with self._power_lock:
            if self._camera_online and self._thread and self._thread.is_alive():
                return True

            cap, active_idx = open_webcam(
                preferred_index=self._settings.camera_index,
                target_fps=self._settings.target_fps,
            )
            if cap is None:
                with self._cond:
                    self._camera_online = False
                    self._camera_enabled = False
                    self._active_camera = None
                    self._latest_raw_frame = None
                    self._latest_jpeg = _make_placeholder_jpeg(
                        "WEBCAM IS OFF",
                        "Host webcam unavailable — switch to Device Camera",
                        self._settings.inference_width,
                        self._settings.inference_height,
                    )
                    self._frame_seq += 1
                    self._cond.notify_all()
                if self._on_device_status:
                    self._on_device_status("offline", "host:none")
                self._broadcaster.publish()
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
            if self._on_device_status:
                self._on_device_status("online", f"host:{active_idx}")
            self._broadcaster.publish()
            return True

    def power_off(self) -> None:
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
                np.zeros(
                    (self._settings.inference_height, self._settings.inference_width, 3),
                    dtype=np.uint8,
                ),
                [],
            )
            self._worker.set_decision(
                AccessDecision(
                    status_text=MSG_CAMERA_OFF,
                    state="idle",
                    color_bgr=COLOR_SLATE,
                    liveness_verdict="OFFLINE",
                    detail="Camera powered off — click Start Camera to resume",
                )
            )
            with self._cond:
                self._camera_online = False
                self._camera_enabled = False
                self._fps = 0.0
                self._latest_raw_frame = None
                self._latest_jpeg = _make_placeholder_jpeg(
                    "WEBCAM IS OFF",
                    "Camera paused — click Start Camera to resume",
                    self._settings.inference_width,
                    self._settings.inference_height,
                )
                self._frame_seq += 1
                self._cond.notify_all()
            if self._on_device_status:
                self._on_device_status("offline", "host:paused")
            self._broadcaster.publish()

    def stop(self) -> None:
        self.power_off()
        self._broadcaster.close()

    def toggle_power(
        self, desired_enabled: bool | None = None
    ) -> tuple[bool, bool, int | None]:
        target = (not self.camera_enabled) if desired_enabled is None else desired_enabled
        if target:
            self.start()
        else:
            self.power_off()
        return self.camera_enabled, self.camera_online, self.active_camera

    def set_inference_paused(self, paused: bool) -> None:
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

            if not paused_for_device and frame_count > self._settings.warmup_frames:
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
                    active_frame = frame_count - self._settings.warmup_frames
                    if (
                        just_woke
                        or active_frame == 1
                        or (active_frame % max(1, self._settings.frame_skip) == 0)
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
            cooldown_rem = self._compute_live_cooldown(decision)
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

    def _compute_live_cooldown(self, decision: AccessDecision) -> int:
        if not decision.granted or not decision.matched_name:
            return 0
        if decision.cooldown_expires_at is not None:
            rem = max(0.0, decision.cooldown_expires_at - time.monotonic())
        else:
            rem = self._pipeline.cooldown_tracker.remaining(decision.matched_name)
        return int(math.ceil(rem)) if rem > 0.05 else 0


class AccessControlService:
    """
    Central application service coordinating SQLAlchemy persistence, CSV audit
    mirroring, biometric ML pipeline, enrollment validation, SSE telemetry,
    and host camera lifecycle.
    """

    def __init__(self, settings: Settings, start_hardware: bool = True) -> None:
        self.settings = settings
        self.settings.db_dir.mkdir(parents=True, exist_ok=True)
        self.lan_url = f"http://{get_local_lan_ip()}:{settings.port}"
        self._csv_lock = threading.Lock()

        # 1. Database layer (SQLite default / PostgreSQL via DATABASE_URL)
        self.db = DatabaseManager(settings.database_url)
        self.db.init_db()
        self._device_node_pk: int | None = self._register_device_node("offline", "initializing")

        # 2. Real-time SSE broadcaster & ML pipeline
        self.broadcaster = TelemetryBroadcaster()
        self.pipeline = BiometricPipeline(
            settings=settings,
            on_grant_logged=self._persist_grant_event,
            on_adaptive_template=self._persist_single_template,
        )
        self.box_tracker = SmoothBoxTracker(
            ema_alpha=settings.box_ema_alpha,
            stale_timeout_sec=settings.box_stale_timeout_sec,
        )
        self.worker = AsyncInferenceWorker(
            pipeline=self.pipeline,
            box_tracker=self.box_tracker,
            on_update=lambda _d: self.broadcaster.publish(),
        )
        self.stream_manager = HostCameraStreamManager(
            settings=settings,
            pipeline=self.pipeline,
            worker=self.worker,
            box_tracker=self.box_tracker,
            broadcaster=self.broadcaster,
            on_device_status=self._update_device_node_status,
        )

        # Sync existing local gallery folders into SQLAlchemy Users table
        self._sync_users_from_disk()

        if start_hardware:
            self.pipeline.preload_models()
            self._sync_embeddings_to_db()
            self.stream_manager.start()

    def shutdown(self) -> None:
        self.stream_manager.stop()
        self.db.dispose()

    # ------------------------------------------------------------------
    # Database Persistence Helpers (Parameterized SQLAlchemy ORM)
    # ------------------------------------------------------------------
    def _register_device_node(self, status: str, camera_source: str) -> int | None:
        with self.db.session_scope() as session:
            node = session.execute(
                select(DeviceNode).where(DeviceNode.node_id == self.settings.device_node_id)
            ).scalar_one_or_none()
            if node is None:
                node = DeviceNode(
                    node_id=self.settings.device_node_id,
                    location=self.settings.device_location,
                    camera_source=camera_source,
                    status=status,
                    last_heartbeat_at=utc_now(),
                )
                session.add(node)
                session.flush()
            else:
                node.location = self.settings.device_location
                node.camera_source = camera_source
                node.status = status
                node.last_heartbeat_at = utc_now()
            return node.id

    def _update_device_node_status(self, status: str, camera_source: str) -> None:
        try:
            self._register_device_node(status, camera_source)
        except Exception:
            pass

    def _sync_users_from_disk(self) -> None:
        disk_users = list_registered_users(self.settings.db_dir)
        if not disk_users:
            return
        with self.db.session_scope() as session:
            for item in disk_users:
                existing = session.execute(
                    select(User).where(User.folder_name == item["folder"])
                ).scalar_one_or_none()
                if existing is None:
                    session.add(
                        User(
                            folder_name=item["folder"],
                            display_name=item["name"],
                            is_active=True,
                        )
                    )

    def _sync_embeddings_to_db(self) -> None:
        records = self.pipeline.recognizer.get_records_snapshot()
        if not records:
            return
        with self.db.session_scope() as session:
            for rec in records:
                self._upsert_template_in_session(session, rec)

    def _persist_single_template(self, rec: TemplateRecord) -> None:
        with self.db.session_scope() as session:
            self._upsert_template_in_session(session, rec)

    @staticmethod
    def _upsert_template_in_session(session, rec: TemplateRecord) -> None:
        user = session.execute(
            select(User).where(User.folder_name == rec.folder)
        ).scalar_one_or_none()
        if user is None:
            user = User(folder_name=rec.folder, display_name=rec.display_name, is_active=True)
            session.add(user)
            session.flush()

        angle = Path(rec.rel_path).stem.lower()
        existing = session.execute(
            select(FaceEmbedding).where(FaceEmbedding.image_rel_path == rec.rel_path)
        ).scalar_one_or_none()
        emb_json = json.dumps([round(float(x), 6) for x in rec.embedding.tolist()])
        if existing is None:
            session.add(
                FaceEmbedding(
                    user_id=user.id,
                    angle=angle,
                    image_rel_path=rec.rel_path,
                    embedding_json=emb_json,
                    mean_luminance=rec.mean_luminance,
                    is_adaptive=angle.startswith("adaptive_"),
                )
            )
        else:
            existing.embedding_json = emb_json
            existing.mean_luminance = rec.mean_luminance

    def _persist_grant_event(
        self,
        person_name: str,
        folder_name: str | None,
        distance_score: float,
        liveness_score: float,
    ) -> None:
        """Persist an ACCESS GRANTED audit row to both SQLAlchemy DB and access_log.csv."""
        # 1. SQLAlchemy database row
        with self.db.session_scope() as session:
            user_id: int | None = None
            if folder_name:
                user = session.execute(
                    select(User).where(User.folder_name == folder_name)
                ).scalar_one_or_none()
                if user is not None:
                    user_id = user.id
            session.add(
                AccessLog(
                    user_id=user_id,
                    device_node_id=self._device_node_pk,
                    person_name=person_name,
                    distance_score=float(distance_score),
                    liveness_score=float(liveness_score),
                    status="ACCESS GRANTED",
                )
            )

        # 2. Mirror to local access_log.csv for lightweight CLI / download parity
        with self._csv_lock:
            log_path = self.settings.log_file
            log_path.parent.mkdir(parents=True, exist_ok=True)
            exists = log_path.exists() and log_path.stat().st_size > 0
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with log_path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if not exists:
                    writer.writerow(CSV_COLUMNS)
                writer.writerow([timestamp, person_name, f"{distance_score:.4f}", "ACCESS GRANTED"])

    # ------------------------------------------------------------------
    # Query & Telemetry Serialization
    # ------------------------------------------------------------------
    def get_recent_logs(self, limit: int = 50) -> list[dict[str, str]]:
        """Read recent access audit entries from SQLAlchemy (with CSV fallback)."""
        with self.db.session_scope() as session:
            rows = session.execute(
                select(AccessLog).order_by(desc(AccessLog.created_at)).limit(limit)
            ).scalars().all()
            if rows:
                return [
                    {
                        "timestamp": r.created_at.astimezone().strftime("%Y-%m-%d %H:%M:%S"),
                        "name": r.person_name,
                        "distance_score": (
                            f"{r.distance_score:.4f}" if r.distance_score is not None else ""
                        ),
                        "status": r.status,
                    }
                    for r in rows
                ]

        # Fallback to existing legacy access_log.csv entries if DB table is fresh
        log_path = self.settings.log_file
        if not log_path.exists() or log_path.stat().st_size == 0:
            return []
        with self._csv_lock:
            try:
                with log_path.open("r", newline="", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    parsed = [
                        {
                            "timestamp": (row.get("timestamp") or "").strip(),
                            "name": (row.get("name") or "").strip(),
                            "distance_score": (row.get("distance_score") or "").strip(),
                            "status": (row.get("status") or "").strip(),
                        }
                        for row in reader
                        if row and any(row.values())
                    ]
                return list(reversed(parsed[-limit:]))
            except OSError:
                return []

    def export_logs_csv(self) -> str:
        log_path = self.settings.log_file
        with self._csv_lock:
            if log_path.exists() and log_path.stat().st_size > 0:
                return log_path.read_text(encoding="utf-8")
        lines = [",".join(CSV_COLUMNS)]
        for row in reversed(self.get_recent_logs(limit=1000)):
            lines.append(
                f"{row['timestamp']},{row['name']},{row['distance_score']},{row['status']}"
            )
        return "\n".join(lines) + "\n"

    def list_users(self) -> list[dict[str, Any]]:
        return list_registered_users(self.settings.db_dir)

    def get_health_payload(self) -> dict[str, Any]:
        db_ok = self.db.health_check()
        users = self.list_users()
        return {
            "status": "ok" if db_ok else "degraded",
            "service": "rgb-face-liveness-access-control",
            "environment": self.settings.app_env,
            "device_node_id": self.settings.device_node_id,
            "device_location": self.settings.device_location,
            "database": {
                "connected": db_ok,
                "dialect": self.db.dialect_name,
            },
            "camera": {
                "enabled": self.stream_manager.camera_enabled,
                "online": self.stream_manager.camera_online,
                "index": self.stream_manager.active_camera,
                "fps": round(self.stream_manager.fps, 1),
            },
            "registered_users": len(users),
            "models": get_manifest_status(self.settings),
        }

    def compute_live_cooldown(self, decision: AccessDecision) -> int:
        if not decision.granted or not decision.matched_name:
            return 0
        if decision.cooldown_expires_at is not None:
            rem = max(0.0, decision.cooldown_expires_at - time.monotonic())
        else:
            rem = self.pipeline.cooldown_tracker.remaining(decision.matched_name)
        return int(math.ceil(rem)) if rem > 0.05 else 0

    def build_status_payload(
        self,
        decision: AccessDecision | None = None,
        fps_override: float | None = None,
        camera_online_override: bool | None = None,
        camera_enabled_override: bool | None = None,
        frame_size: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        dec = decision or self.worker.latest_decision
        users = self.list_users()
        logs = self.get_recent_logs(limit=50)
        cooldown_rem = self.compute_live_cooldown(dec)

        payload: dict[str, Any] = {
            "status": dec.status_text,
            "state": dec.state,
            "granted": dec.granted,
            "standby": dec.standby,
            "name": dec.matched_name,
            "distance_score": (
                round(dec.distance_score, 4) if dec.distance_score is not None else None
            ),
            "similarity_pct": dec.similarity_pct,
            "threshold": self.settings.strict_threshold,
            "top2_margin": self.settings.top2_margin,
            "liveness": dec.liveness_verdict,
            "antispoof_score": (
                round(dec.antispoof_score, 3) if dec.antispoof_score is not None else None
            ),
            "cooldown_remaining_sec": cooldown_rem,
            "cooldown_sec": self.settings.cooldown_sec,
            "cooldown_active": cooldown_rem > 0,
            "adaptive_saved": dec.adaptive_saved,
            "adaptive_learning": self.settings.adaptive_learning,
            "detail": dec.detail,
            "boxes": [list(b) for b in dec.boxes],
            "fps": round(
                self.stream_manager.fps if fps_override is None else fps_override, 1
            ),
            "camera_index": self.stream_manager.active_camera,
            "camera_online": (
                self.stream_manager.camera_online
                if camera_online_override is None
                else camera_online_override
            ),
            "camera_enabled": (
                self.stream_manager.camera_enabled
                if camera_enabled_override is None
                else camera_enabled_override
            ),
            "registered_users_count": len(users),
            "lan_url": self.lan_url,
            "recent_logs": logs,
        }
        if frame_size is not None:
            payload["frame_width"] = frame_size[0]
            payload["frame_height"] = frame_size[1]
        return payload

    # ------------------------------------------------------------------
    # Biometric Analysis & Hardened Enrollment Workflows
    # ------------------------------------------------------------------
    def analyze_external_frame(self, frame: np.ndarray) -> dict[str, Any]:
        h, w = frame.shape[:2]
        decision = self.pipeline.evaluate_frame(frame, log_if_granted=True)
        self.worker.set_decision(decision)
        body = self.build_status_payload(
            decision=decision,
            fps_override=float(self.settings.target_fps),
            camera_online_override=True,
            camera_enabled_override=True,
            frame_size=(w, h),
        )
        body["ok"] = True
        return body

    def _safe_person_dir(self, folder_name: str) -> Path:
        """Resolve `authorized_faces/<folder_name>` and verify it cannot escape db_dir."""
        db_root = self.settings.db_dir.resolve()
        target = (db_root / folder_name).resolve()
        if target.parent != db_root:
            raise ValueError("Invalid target directory.")
        return target

    def enroll_single_angle(
        self,
        raw_name: str,
        angle: str,
        frame: np.ndarray,
        check_liveness: bool = True,
        finalize: bool = False,
    ) -> tuple[dict[str, Any], int]:
        folder_name, err = validate_and_sanitize_name(raw_name)
        if err or not folder_name:
            return {"ok": False, "error": err or "Invalid name."}, 400

        clean_angle = angle.strip().lower()
        if clean_angle not in REQUIRED_ANGLES:
            return (
                {
                    "ok": False,
                    "error": f"Invalid angle '{angle}'. Expected one of {list(REQUIRED_ANGLES)}.",
                },
                400,
            )

        try:
            person_dir = self._safe_person_dir(folder_name)
        except ValueError:
            return {"ok": False, "error": "Invalid employee name."}, 400

        with self.pipeline.model_lock:
            is_valid, msg, _ = validate_frame_for_registration(
                frame,
                check_liveness=check_liveness,
                min_sharpness=self.settings.registration_min_sharpness,
                min_face_size_px=self.settings.min_face_size_px,
            )
            if not is_valid:
                return {"ok": False, "error": msg, "angle": clean_angle}, 400

            person_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(person_dir / f"{clean_angle}.jpg"), frame)

            captured = [a for a in REQUIRED_ANGLES if (person_dir / f"{a}.jpg").exists()]
            remaining = [a for a in REQUIRED_ANGLES if a not in captured]
            complete = len(remaining) == 0

        self._sync_users_from_disk()
        if complete or finalize:
            self.pipeline.refresh_database()
            self._sync_embeddings_to_db()
            self.broadcaster.publish()

        display = folder_to_display_name(folder_name)
        return (
            {
                "ok": True,
                "name": display,
                "folder": folder_name,
                "angle": clean_angle,
                "captured_angles": captured,
                "remaining_angles": remaining,
                "complete": complete,
                "message": (
                    f"Enrollment complete for '{display}' — CLAHE ArcFace gallery updated!"
                    if complete
                    else f"Captured '{clean_angle}' angle ({len(captured)}/3). Next: {', '.join(remaining)}."
                ),
            },
            201 if complete else 200,
        )

    def enroll_three_images(
        self,
        raw_name: str,
        angle_frames: dict[str, np.ndarray],
        check_liveness: bool = False,
    ) -> tuple[dict[str, Any], int]:
        folder_name, err = validate_and_sanitize_name(raw_name)
        if err or not folder_name:
            return {"ok": False, "error": err or "Invalid name."}, 400

        try:
            person_dir = self._safe_person_dir(folder_name)
        except ValueError:
            return {"ok": False, "error": "Invalid employee name."}, 400

        with self.pipeline.model_lock:
            for angle in REQUIRED_ANGLES:
                img = angle_frames.get(angle)
                if img is None:
                    return {"ok": False, "error": f"Missing '{angle}' image."}, 400
                is_valid, msg, _ = validate_frame_for_registration(
                    img,
                    check_liveness=check_liveness,
                    min_sharpness=self.settings.registration_min_sharpness,
                    min_face_size_px=self.settings.min_face_size_px,
                )
                if not is_valid:
                    return {"ok": False, "error": f"'{angle}' photo rejected: {msg}"}, 400

            person_dir.mkdir(parents=True, exist_ok=True)
            for angle in REQUIRED_ANGLES:
                cv2.imwrite(str(person_dir / f"{angle}.jpg"), angle_frames[angle])

        self._sync_users_from_disk()
        self.pipeline.refresh_database()
        self._sync_embeddings_to_db()
        self.broadcaster.publish()

        display = folder_to_display_name(folder_name)
        return (
            {
                "ok": True,
                "name": display,
                "folder": folder_name,
                "captured_angles": list(REQUIRED_ANGLES),
                "complete": True,
                "message": f"Registered '{display}' (3 uploaded photos) and refreshed gallery.",
            },
            201,
        )
