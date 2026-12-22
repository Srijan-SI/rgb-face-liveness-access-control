"""
Module Purpose:
    Central service layer (`AccessControlService`) decoupling Flask HTTP routes
    from SQLAlchemy persistence, Fernet embedding encryption at rest, zero-photo
    biometric enrollment/deletion, host webcam streaming, and SSE broadcasting.

Invoked By:
    `app/__init__.py` (factory wiring), `app/api/routes.py`,
    `app/api/stream.py`, and `app/api/users.py`.

Dependencies & Data Flow:
    Hydrates encrypted 512-D vectors from `app/db` (`User`, `FaceEmbedding`)
    into `app/ml/pipeline.py` -> runs 30+ FPS `HostCameraStreamManager` with
    `MotionWakeDetector` -> persists verified grants exclusively to SQLAlchemy
    `AccessLog` -> pushes live JSON telemetry to browsers via `TelemetryBroadcaster`.
    Raw facial images are never written to disk.

Configurable Parameters:
    All runtime settings via `app.config.Settings` (loaded from `.env`).
"""

from __future__ import annotations

import base64
import csv
import io
import logging
import math
import socket
import threading
import time
from typing import Any, Iterator

import cv2
import numpy as np
from sqlalchemy import desc, select
from sqlalchemy.orm import joinedload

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
from app.db.crypto import EmbeddingCipher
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
    compute_mean_luminance,
    extract_arcface_embedding,
    folder_to_display_name,
    validate_and_sanitize_name,
    validate_frame_for_registration,
)

logger = logging.getLogger(__name__)

CSV_COLUMNS = ("timestamp", "name", "distance_score", "liveness_score", "status")


def get_local_lan_ip() -> str:
    """Resolve the host interface's LAN IPv4 address for mobile WebRTC access."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def decode_base64_image(
    data_url: str, max_bytes: int
) -> tuple[np.ndarray | None, str | None]:
    """Decode a base64 / data-URL image strictly in RAM with size & integrity validation."""
    if not isinstance(data_url, str) or not data_url.strip():
        return None, "Missing image payload."
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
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


def decode_uploaded_file(
    file_storage, max_bytes: int
) -> tuple[np.ndarray | None, str | None]:
    """Decode a multipart uploaded image strictly in RAM without writing to disk."""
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
    """Generate a dark-slate status frame when the host webcam is offline or paused."""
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
    """Thread-safe condition variable driving low-latency SSE `/api/stream` pushes."""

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
    """Format compact, non-clipping label text for the per-face bounding-box badge."""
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
    low-CPU motion standby, EMA + template tracking, and hardware power toggle.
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
        """Open host webcam hardware (with `[1, 0, 2]` fallback) and begin 30+ FPS loop."""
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
        """Stop background threads, release webcam hardware, and enter WEBCAM IS OFF state."""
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
        """Release camera hardware and terminate active SSE subscribers cleanly."""
        self.power_off()
        self._broadcaster.close()

    def toggle_power(
        self, desired_enabled: bool | None = None
    ) -> tuple[bool, bool, int | None]:
        """Toggle or explicitly set host webcam power state."""
        target = (not self.camera_enabled) if desired_enabled is None else desired_enabled
        if target:
            self.start()
        else:
            self.power_off()
        return self.camera_enabled, self.camera_online, self.active_camera

    def set_inference_paused(self, paused: bool) -> None:
        """Suspend host inference when browser WebRTC camera mode is active."""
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
        """Return a thread-safe in-RAM copy of the latest raw BGR webcam frame."""
        with self._lock:
            if self._latest_raw_frame is None:
                return None
            return self._latest_raw_frame.copy()

    def iter_mjpeg_frames(self) -> Iterator[bytes]:
        """Yield multipart MJPEG frames for `/video_feed` clients."""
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
    Zero-photo biometric access control orchestrator backed exclusively by
    SQLAlchemy (`User`, `FaceEmbedding`, `DeviceNode`, `AccessLog`) with optional
    Fernet encryption at rest.
    """

    def __init__(self, settings: Settings, start_hardware: bool = True) -> None:
        self.settings = settings
        self.lan_url = f"http://{get_local_lan_ip()}:{settings.port}"
        self.cipher = EmbeddingCipher(settings.embedding_encryption_key)

        # 1. Relational database initialization (SQLite local / PostgreSQL production)
        self.db = DatabaseManager(settings.database_url)
        self.db.init_db()
        self._device_node_pk: int | None = self._register_device_node(
            "offline", "initializing"
        )

        # 2. SSE broadcaster & zero-photo biometric pipeline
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

        # Hydrate in-memory vector gallery strictly from relational DB
        self.hydrate_embeddings_from_db()

        if start_hardware:
            self.pipeline.preload_models()
            self.stream_manager.start()

    def shutdown(self) -> None:
        """Gracefully release camera hardware, worker threads, and DB pools."""
        self.stream_manager.stop()
        self.db.dispose()

    # ------------------------------------------------------------------
    # Relational Database Operations (Parameterized SQLAlchemy 2.x)
    # ------------------------------------------------------------------
    def _register_device_node(self, status: str, camera_source: str) -> int | None:
        with self.db.session_scope() as session:
            node = session.execute(
                select(DeviceNode).where(
                    DeviceNode.node_id == self.settings.device_node_id
                )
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
        except Exception as exc:
            logger.warning("DeviceNode heartbeat update failed (%s): %s", status, exc)

    def hydrate_embeddings_from_db(self) -> int:
        """Load all active users' 512-D vectors from SQLAlchemy into RAM (decrypting if encrypted)."""
        records: list[TemplateRecord] = []
        with self.db.session_scope() as session:
            rows = (
                session.execute(
                    select(FaceEmbedding)
                    .options(joinedload(FaceEmbedding.user))
                    .join(User, FaceEmbedding.user_id == User.id)
                    .where(User.is_active.is_(True))
                )
                .scalars()
                .all()
            )
            for row in rows:
                try:
                    vec = self.cipher.deserialize(row.embedding_json)
                except Exception as exc:
                    # Log key mismatch or corrupt payload explicitly without crashing boot
                    logger.error(
                        "Skipping unreadable FaceEmbedding id=%s (%s): %s",
                        row.id,
                        row.image_rel_path,
                        exc,
                    )
                    continue
                records.append(
                    TemplateRecord(
                        folder=row.user.folder_name,
                        display_name=row.user.display_name,
                        angle=row.angle,
                        template_key=row.image_rel_path,
                        embedding=vec,
                        mean_luminance=float(row.mean_luminance),
                        is_adaptive=bool(row.is_adaptive),
                    )
                )
        return self.pipeline.recognizer.load_records(records)

    def _persist_single_template(self, rec: TemplateRecord) -> None:
        """Persist a single zero-photo embedding vector (base or adaptive) into SQLAlchemy."""
        encrypted_payload = self.cipher.serialize(rec.embedding)
        with self.db.session_scope() as session:
            user = session.execute(
                select(User).where(User.folder_name == rec.folder)
            ).scalar_one_or_none()
            if user is None:
                user = User(
                    folder_name=rec.folder,
                    display_name=rec.display_name,
                    is_active=True,
                )
                session.add(user)
                session.flush()

            existing = session.execute(
                select(FaceEmbedding).where(
                    FaceEmbedding.image_rel_path == rec.template_key
                )
            ).scalar_one_or_none()
            if existing is None:
                session.add(
                    FaceEmbedding(
                        user_id=user.id,
                        angle=rec.angle,
                        image_rel_path=rec.template_key,
                        embedding_json=encrypted_payload,
                        mean_luminance=rec.mean_luminance,
                        is_adaptive=rec.is_adaptive,
                    )
                )
            else:
                existing.embedding_json = encrypted_payload
                existing.mean_luminance = rec.mean_luminance
                existing.is_adaptive = rec.is_adaptive

    def _persist_grant_event(
        self,
        person_name: str,
        folder_name: str | None,
        distance_score: float,
        liveness_score: float,
    ) -> None:
        """Write an immutable `ACCESS GRANTED` record strictly to SQLAlchemy `access_logs`."""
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

    # ------------------------------------------------------------------
    # Query, User Management & Database-Backed CSV Export
    # ------------------------------------------------------------------
    def get_recent_logs(self, limit: int = 50) -> list[dict[str, str]]:
        """Query the latest audit entries directly from SQLAlchemy `access_logs`."""
        with self.db.session_scope() as session:
            rows = (
                session.execute(
                    select(AccessLog).order_by(desc(AccessLog.created_at)).limit(limit)
                )
                .scalars()
                .all()
            )
            return [
                {
                    "timestamp": r.created_at.astimezone().strftime("%Y-%m-%d %H:%M:%S"),
                    "name": r.person_name,
                    "distance_score": (
                        f"{r.distance_score:.4f}" if r.distance_score is not None else ""
                    ),
                    "liveness_score": (
                        f"{r.liveness_score:.2f}" if r.liveness_score is not None else ""
                    ),
                    "status": r.status,
                }
                for r in rows
            ]

    def iter_logs_csv(self) -> Iterator[str]:
        """Yield RFC-4180 CSV rows directly from SQLAlchemy `access_logs` in constant memory."""
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(CSV_COLUMNS)
        yield buf.getvalue()
        buf.seek(0)
        buf.truncate(0)

        with self.db.session_scope() as session:
            stream = (
                session.execute(select(AccessLog).order_by(desc(AccessLog.created_at)))
                .scalars()
                .yield_per(500)
            )
            for r in stream:
                writer.writerow(
                    [
                        r.created_at.astimezone().strftime("%Y-%m-%d %H:%M:%S"),
                        r.person_name,
                        f"{r.distance_score:.4f}" if r.distance_score is not None else "",
                        f"{r.liveness_score:.2f}" if r.liveness_score is not None else "",
                        r.status,
                    ]
                )
                yield buf.getvalue()
                buf.seek(0)
                buf.truncate(0)

    def export_logs_csv(self) -> str:
        """Materialize the streamed RFC-4180 CSV export as a string for direct callers."""
        return "".join(self.iter_logs_csv())

    def list_users(self) -> list[dict[str, Any]]:
        """List all enrolled active users and their stored template angles from SQLAlchemy."""
        with self.db.session_scope() as session:
            users = (
                session.execute(
                    select(User)
                    .options(joinedload(User.embeddings))
                    .where(User.is_active.is_(True))
                    .order_by(User.display_name.asc())
                )
                .unique()
                .scalars()
                .all()
            )
            result: list[dict[str, Any]] = []
            for u in users:
                angles = sorted(e.angle for e in u.embeddings)
                base_angles = [a for a in angles if a in REQUIRED_ANGLES]
                adaptive_count = sum(1 for e in u.embeddings if e.is_adaptive)
                result.append(
                    {
                        "id": u.id,
                        "folder": u.folder_name,
                        "name": u.display_name,
                        "angles": angles,
                        "base_angles": base_angles,
                        "adaptive_count": adaptive_count,
                        "template_count": len(u.embeddings),
                        "complete": all(req in base_angles for req in REQUIRED_ANGLES),
                    }
                )
            return result

    def delete_user(self, raw_folder: str) -> tuple[dict[str, Any], int]:
        """Remove an enrolled user and cascade-delete all their FaceEmbedding vectors."""
        folder_name, err = validate_and_sanitize_name(raw_folder)
        if err or not folder_name:
            return {"ok": False, "error": err or "Invalid user identifier."}, 400

        with self.db.session_scope() as session:
            user = session.execute(
                select(User).where(User.folder_name == folder_name)
            ).scalar_one_or_none()
            if user is None:
                return {"ok": False, "error": "User not found."}, 404
            display_name = user.display_name
            session.delete(user)

        self.pipeline.recognizer.remove_user(folder_name)
        self.broadcaster.publish()
        return {
            "ok": True,
            "folder": folder_name,
            "name": display_name,
            "message": f"Deleted user '{display_name}' and purged all stored biometric vectors.",
        }, 200

    def get_health_payload(self) -> dict[str, Any]:
        """Return readiness probe telemetry for orchestrators (Docker/K8s/systemd)."""
        db_ok = self.db.health_check()
        users = self.list_users()
        return {
            "status": "ok" if db_ok else "degraded",
            "service": "rgb-face-liveness-access-control",
            "environment": self.settings.app_env,
            "device_node_id": self.settings.device_node_id,
            "device_location": self.settings.device_location,
            "storage_mode": "zero-photo-embeddings-only",
            "encryption_at_rest": self.cipher.enabled,
            "admin_auth_enabled": bool(self.settings.admin_api_key),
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
            "encryption_at_rest": self.cipher.enabled,
            "admin_auth_required": bool(self.settings.admin_api_key),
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
    # Biometric Analysis & Zero-Photo Enrollment (RAM -> Vector -> DB)
    # ------------------------------------------------------------------
    def analyze_external_frame(self, frame: np.ndarray) -> dict[str, Any]:
        """Run all 4 security gates in RAM on a WebRTC frame and immediately discard it."""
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

    def enroll_single_angle(
        self,
        raw_name: str,
        angle: str,
        frame: np.ndarray,
        check_liveness: bool = True,
    ) -> tuple[dict[str, Any], int]:
        """
        Zero-photo single-angle enrollment: validates live frame in RAM,
        extracts 512-D CLAHE ArcFace embedding, encrypts & persists vector to
        SQLAlchemy, updates in-memory recognizer, and discards raw image bytes.
        """
        folder_name, err = validate_and_sanitize_name(raw_name)
        if err or not folder_name:
            return {"ok": False, "error": err or "Invalid employee name."}, 400

        clean_angle = angle.strip().lower()
        if clean_angle not in REQUIRED_ANGLES:
            return (
                {
                    "ok": False,
                    "error": f"Invalid angle '{angle}'. Expected one of {list(REQUIRED_ANGLES)}.",
                },
                400,
            )

        display_name = folder_to_display_name(folder_name)
        with self.pipeline.model_lock:
            is_valid, msg, det = validate_frame_for_registration(
                frame,
                check_liveness=check_liveness,
                min_sharpness=self.settings.registration_min_sharpness,
                min_face_size_px=self.settings.min_face_size_px,
            )
            if not is_valid or det is None:
                return {"ok": False, "error": msg, "angle": clean_angle}, 400

            embedding = extract_arcface_embedding(det.aligned_face_bgr)
            luminance = compute_mean_luminance(det.aligned_face_bgr)

        record = TemplateRecord(
            folder=folder_name,
            display_name=display_name,
            angle=clean_angle,
            template_key=f"{folder_name}/{clean_angle}",
            embedding=embedding,
            mean_luminance=luminance,
            is_adaptive=False,
        )
        self._persist_single_template(record)
        self.pipeline.recognizer.upsert_record(record)

        # Compute completion state strictly from SQLAlchemy records
        user_angles = [
            r.angle
            for r in self.pipeline.recognizer.get_records_snapshot()
            if r.folder == folder_name and r.angle in REQUIRED_ANGLES
        ]
        captured = [a for a in REQUIRED_ANGLES if a in user_angles]
        remaining = [a for a in REQUIRED_ANGLES if a not in captured]
        complete = len(remaining) == 0

        self.broadcaster.publish()
        return (
            {
                "ok": True,
                "name": display_name,
                "folder": folder_name,
                "angle": clean_angle,
                "captured_angles": captured,
                "remaining_angles": remaining,
                "complete": complete,
                "storage_mode": "zero-photo-embeddings-only",
                "message": (
                    f"Enrollment complete for '{display_name}' — encrypted vectors stored (0 photos saved)."
                    if complete
                    else f"Stored '{clean_angle}' vector ({len(captured)}/3). Next: {', '.join(remaining)}."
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
        """
        Zero-photo 3-pose enrollment: validates all 3 frames in RAM, extracts
        512-D CLAHE ArcFace vectors, persists encrypted embeddings atomically to
        SQLAlchemy, updates in-memory matcher, and discards all raw pixel buffers.
        """
        folder_name, err = validate_and_sanitize_name(raw_name)
        if err or not folder_name:
            return {"ok": False, "error": err or "Invalid employee name."}, 400

        display_name = folder_to_display_name(folder_name)
        extracted_records: list[TemplateRecord] = []

        with self.pipeline.model_lock:
            for angle in REQUIRED_ANGLES:
                img = angle_frames.get(angle)
                if img is None:
                    return {"ok": False, "error": f"Missing '{angle}' image."}, 400
                is_valid, msg, det = validate_frame_for_registration(
                    img,
                    check_liveness=check_liveness,
                    min_sharpness=self.settings.registration_min_sharpness,
                    min_face_size_px=self.settings.min_face_size_px,
                )
                if not is_valid or det is None:
                    return {"ok": False, "error": f"'{angle}' photo rejected: {msg}"}, 400

                embedding = extract_arcface_embedding(det.aligned_face_bgr)
                luminance = compute_mean_luminance(det.aligned_face_bgr)
                extracted_records.append(
                    TemplateRecord(
                        folder=folder_name,
                        display_name=display_name,
                        angle=angle,
                        template_key=f"{folder_name}/{angle}",
                        embedding=embedding,
                        mean_luminance=luminance,
                        is_adaptive=False,
                    )
                )

        for rec in extracted_records:
            self._persist_single_template(rec)
            self.pipeline.recognizer.upsert_record(rec)

        self.broadcaster.publish()
        return (
            {
                "ok": True,
                "name": display_name,
                "folder": folder_name,
                "captured_angles": list(REQUIRED_ANGLES),
                "complete": True,
                "storage_mode": "zero-photo-embeddings-only",
                "message": (
                    f"Enrolled '{display_name}' (3 vectors persisted to database; 0 images written to disk)."
                ),
            },
            201,
        )
