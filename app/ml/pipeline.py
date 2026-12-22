"""
Unified real-time biometric inference & strict per-person cooldown orchestrator
(`app/ml/pipeline.py`).

Executes all 4 security rules sequentially:
  1. Single-Person Entry Only (RetinaFace)
  2. RGB Liveness / Anti-Spoofing (MiniFASNet)
  3. CLAHE-Normalized ArcFace Twin-Safe Recognition (<= 0.54, top-2 gap >= 0.10)
  4. Per-Person 15-Second Cooldown Isolation + Adaptive Template Learning
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from app.config import (
    COLOR_AMBER,
    COLOR_GREEN,
    COLOR_RED,
    COLOR_SLATE,
    MSG_BLURRY_FRAME,
    MSG_MULTIPLE_PEOPLE,
    MSG_NO_FACE,
    MSG_NO_USERS,
    MSG_SETTLING,
    MSG_SPOOF_DETECTED,
    MSG_TWIN_MISMATCH,
    Settings,
)
from app.ml.detector import Box, SmoothBoxTracker, compute_sharpness, detect_faces
from app.ml.liveness import evaluate_liveness
from app.ml.model_registry import preload_all_models
from app.ml.recognizer import (
    FaceRecognizer,
    TemplateRecord,
    clear_stale_caches,
    extract_arcface_embedding,
    has_registered_faces,
)


def _normalize_person_key(name: str) -> str:
    return " ".join(name.strip().lower().split())


class PerPersonCooldownTracker:
    """
    Thread-safe per-person cooldown gate (default 15.0 seconds).

    Strictly keyed by each individual's normalized identity:
      - Person A staying in view: suppresses duplicate logs/prints for 15s and
        reports live remaining countdown seconds.
      - Person B stepping in right after: evaluated and logged immediately with
        zero delay (Person A's cooldown NEVER affects Person B).
    """

    def __init__(self, cooldown_sec: float = 15.0) -> None:
        self._cooldown_sec = max(0.0, float(cooldown_sec))
        self._last_granted: dict[str, float] = {}
        self._lock = threading.Lock()

    @property
    def cooldown_sec(self) -> float:
        return self._cooldown_sec

    def remaining(self, name: str, now: float | None = None) -> float:
        current_time = time.monotonic() if now is None else now
        key = _normalize_person_key(name)
        with self._lock:
            last = self._last_granted.get(key)
            if last is None:
                return 0.0
            return max(0.0, self._cooldown_sec - (current_time - last))

    def check_and_record(
        self, name: str, now: float | None = None
    ) -> tuple[bool, float, float]:
        """
        Return `(should_log, cooldown_remaining_sec, cooldown_expires_at)`.
        """
        current_time = time.monotonic() if now is None else now
        key = _normalize_person_key(name)
        with self._lock:
            last = self._last_granted.get(key)
            if last is not None:
                elapsed = current_time - last
                if elapsed < self._cooldown_sec:
                    expires_at = last + self._cooldown_sec
                    return False, max(0.0, expires_at - current_time), expires_at

            self._last_granted[key] = current_time
            expires_at = current_time + self._cooldown_sec
            return True, self._cooldown_sec, expires_at


@dataclass
class AccessDecision:
    """Structured biometric verdict shared by HUD rendering, SSE, and REST APIs."""

    status_text: str
    state: str                       # "granted" | "denied" | "warning" | "idle"
    color_bgr: tuple[int, int, int]
    granted: bool = False
    matched_name: str | None = None
    matched_folder: str | None = None
    distance_score: float | None = None
    similarity_pct: float | None = None
    liveness_verdict: str = "PENDING"
    antispoof_score: float | None = None
    detail: str = ""
    boxes: list[Box] = field(default_factory=list)
    adaptive_saved: bool = False
    cooldown_remaining_sec: float = 0.0
    cooldown_expires_at: float | None = None
    standby: bool = False


class BiometricPipeline:
    """
    Thread-safe ML pipeline orchestrator cleanly decoupled from Flask routes
    and SQLAlchemy internals via explicit callbacks.
    """

    def __init__(
        self,
        settings: Settings,
        on_grant_logged: Callable[[str, str | None, float, float], None] | None = None,
        on_adaptive_template: Callable[[TemplateRecord], None] | None = None,
    ) -> None:
        self.settings = settings
        self.model_lock = threading.Lock()
        self.recognizer = FaceRecognizer(settings)
        self.cooldown_tracker = PerPersonCooldownTracker(
            cooldown_sec=settings.cooldown_sec
        )
        self._on_grant_logged = on_grant_logged
        self._on_adaptive_template = on_adaptive_template
        self._models_loaded = False

    @property
    def models_loaded(self) -> bool:
        return self._models_loaded

    def preload_models(self) -> int:
        """Pre-load RetinaFace, MiniFASNet, ArcFace, warm up graphs, and index gallery."""
        print("Pre-loading open-source biometric models (first run fetches weights)...")
        t0 = time.monotonic()
        with self.model_lock:
            preload_all_models()
            count = self.recognizer.ensure_index_ready(force_rebuild=False)
            self._models_loaded = True
        print(
            f"Biometric models ready in {time.monotonic() - t0:.1f}s "
            f"({count} indexed face template(s)).\n"
        )
        return count

    def refresh_database(self) -> int:
        """Clear stale cache files and rebuild the CLAHE ArcFace template index."""
        with self.model_lock:
            clear_stale_caches(self.settings.db_dir)
            return self.recognizer.ensure_index_ready(force_rebuild=True)

    def evaluate_frame(
        self, frame: np.ndarray, log_if_granted: bool = True
    ) -> AccessDecision:
        """Run Rules 1 -> 2 -> Sharpness -> 3 -> 4 sequentially on one RGB frame."""
        with self.model_lock:
            infer_frame, detections = detect_faces(
                frame,
                anti_spoofing=True,
                inference_size=(
                    self.settings.inference_width,
                    self.settings.inference_height,
                ),
                vertical_pad_ratio=self.settings.box_vertical_padding_ratio,
                horizontal_pad_ratio=self.settings.box_horizontal_padding_ratio,
            )

            if not detections:
                if not has_registered_faces(self.settings.db_dir):
                    return AccessDecision(
                        status_text=MSG_NO_USERS,
                        state="warning",
                        color_bgr=COLOR_AMBER,
                        liveness_verdict="PENDING",
                        detail="Enroll an employee using the Guided 3-Angle Enrollment panel",
                    )
                return AccessDecision(
                    status_text=MSG_NO_FACE,
                    state="idle",
                    color_bgr=COLOR_SLATE,
                    liveness_verdict="PENDING",
                    detail="Waiting for a single face in view",
                )

            boxes = [d.box for d in detections]

            # Rule 1: Single-Person Entry Only (RetinaFace)
            if len(detections) > 1:
                return AccessDecision(
                    status_text=MSG_MULTIPLE_PEOPLE,
                    state="denied",
                    color_bgr=COLOR_RED,
                    granted=False,
                    liveness_verdict="BLOCKED (MULTIPLE FACES)",
                    detail=f"Detected {len(detections)} faces via RetinaFace — entry blocked",
                    boxes=boxes,
                )

            # Rule 2: RGB Liveness / Anti-Spoofing (MiniFASNet)
            det = detections[0]
            liveness = evaluate_liveness(det)
            if not liveness.is_real:
                return AccessDecision(
                    status_text=MSG_SPOOF_DETECTED,
                    state="denied",
                    color_bgr=COLOR_RED,
                    granted=False,
                    liveness_verdict=liveness.verdict,
                    antispoof_score=liveness.score,
                    detail=(
                        f"MiniFASNet liveness failed (confidence={liveness.score:.2f}) "
                        "— matching skipped"
                    ),
                    boxes=boxes,
                )

            if not has_registered_faces(self.settings.db_dir):
                return AccessDecision(
                    status_text=MSG_NO_USERS,
                    state="warning",
                    color_bgr=COLOR_AMBER,
                    granted=False,
                    liveness_verdict=liveness.verdict,
                    antispoof_score=liveness.score,
                    detail=f"Live ({liveness.score:.2f}) | Enroll an authorized user to enable unlocking",
                    boxes=boxes,
                )

            # Focus / Sharpness Gate
            if self.settings.min_sharpness > 0:
                ix, iy, iw, ih = det.infer_box
                crop = infer_frame[iy : iy + ih, ix : ix + iw]
                sharpness = compute_sharpness(crop)
                if sharpness < self.settings.min_sharpness:
                    return AccessDecision(
                        status_text=MSG_BLURRY_FRAME,
                        state="warning",
                        color_bgr=COLOR_AMBER,
                        granted=False,
                        liveness_verdict=liveness.verdict,
                        antispoof_score=liveness.score,
                        detail=(
                            f"Blurry frame skipped (sharpness={sharpness:.1f} < "
                            f"{self.settings.min_sharpness:.1f})"
                        ),
                        boxes=boxes,
                    )

            # Rule 3: CLAHE-Normalized ArcFace Twin-Safe Recognition
            self.recognizer.ensure_index_ready(force_rebuild=False)
            query_embedding = extract_arcface_embedding(det.aligned_face_bgr)
            match = self.recognizer.match_embedding(query_embedding)

            if match.is_match and match.matched_name and match.best_distance is not None:
                adaptive_saved = False
                if match.matched_folder:
                    learned = self.recognizer.maybe_learn_adaptive_template(
                        folder=match.matched_folder,
                        display_name=match.matched_name,
                        full_frame=frame,
                        aligned_face_bgr=det.aligned_face_bgr,
                        embedding=query_embedding,
                        liveness_score=liveness.score,
                        cosine_dist=match.best_distance,
                    )
                    if learned is not None:
                        adaptive_saved = True
                        _, rec = learned
                        if self._on_adaptive_template is not None:
                            try:
                                self._on_adaptive_template(rec)
                            except Exception:
                                pass

                # Rule 4: Per-Person 15-Second Cooldown Audit Persistence
                cooldown_rem = 0.0
                cooldown_exp: float | None = None
                if log_if_granted:
                    should_log, cooldown_rem, cooldown_exp = (
                        self.cooldown_tracker.check_and_record(match.matched_name)
                    )
                    if should_log:
                        print(
                            f"[ACCESS GRANTED] Welcome {match.matched_name} "
                            f"(cosine={match.best_distance:.4f}, liveness={liveness.score:.2f})"
                        )
                        if self._on_grant_logged is not None:
                            self._on_grant_logged(
                                match.matched_name,
                                match.matched_folder,
                                match.best_distance,
                                liveness.score,
                            )
                else:
                    cooldown_rem = self.cooldown_tracker.remaining(match.matched_name)
                    if cooldown_rem > 0:
                        cooldown_exp = time.monotonic() + cooldown_rem

                extra = " | Adaptive template learned" if adaptive_saved else ""
                return AccessDecision(
                    status_text=f"ACCESS GRANTED - Welcome {match.matched_name}",
                    state="granted",
                    color_bgr=COLOR_GREEN,
                    granted=True,
                    matched_name=match.matched_name,
                    matched_folder=match.matched_folder,
                    distance_score=match.best_distance,
                    similarity_pct=match.similarity_pct,
                    liveness_verdict=liveness.verdict,
                    antispoof_score=liveness.score,
                    detail=f"Live ({liveness.score:.2f}) | {match.detail}{extra}",
                    boxes=boxes,
                    adaptive_saved=adaptive_saved,
                    cooldown_remaining_sec=cooldown_rem,
                    cooldown_expires_at=cooldown_exp,
                )

            return AccessDecision(
                status_text=MSG_TWIN_MISMATCH,
                state="denied",
                color_bgr=COLOR_RED,
                granted=False,
                matched_name=match.matched_name,
                matched_folder=match.matched_folder,
                distance_score=match.best_distance,
                similarity_pct=match.similarity_pct,
                liveness_verdict=liveness.verdict,
                antispoof_score=liveness.score,
                detail=f"Live ({liveness.score:.2f}) | {match.detail}",
                boxes=boxes,
            )


class AsyncInferenceWorker:
    """Restartable background daemon thread executing `BiometricPipeline`."""

    def __init__(
        self,
        pipeline: BiometricPipeline,
        box_tracker: SmoothBoxTracker,
        on_update: Callable[[AccessDecision], None] | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._box_tracker = box_tracker
        self._on_update = on_update
        self._lock = threading.Lock()
        self._frame_ready = threading.Event()
        self._stop_event = threading.Event()

        self._pending_frame: np.ndarray | None = None
        self._busy = False
        self._latest_decision = AccessDecision(
            status_text=MSG_SETTLING,
            state="warning",
            color_bgr=COLOR_AMBER,
            liveness_verdict="PENDING",
            detail="Allowing webcam auto-exposure to settle...",
        )
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._frame_ready.clear()
            self._pending_frame = None
            self._busy = False
            self._thread = threading.Thread(
                target=self._run_loop, name="BiometricInferenceWorker", daemon=True
            )
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._frame_ready.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        with self._lock:
            self._pending_frame = None
            self._busy = False

    def submit(self, frame: np.ndarray) -> bool:
        with self._lock:
            if self._busy or self._stop_event.is_set():
                return False
            self._pending_frame = frame.copy()
            self._busy = True
        self._frame_ready.set()
        return True

    @property
    def latest_decision(self) -> AccessDecision:
        with self._lock:
            return self._latest_decision

    def _notify(self, decision: AccessDecision) -> None:
        if self._on_update is not None:
            try:
                self._on_update(decision)
            except Exception:
                pass

    def set_decision(self, decision: AccessDecision) -> None:
        with self._lock:
            self._latest_decision = decision
        self._notify(decision)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._frame_ready.wait(timeout=0.1):
                continue
            self._frame_ready.clear()
            if self._stop_event.is_set():
                break

            with self._lock:
                frame = self._pending_frame
                self._pending_frame = None

            if frame is None:
                with self._lock:
                    self._busy = False
                continue

            try:
                decision = self._pipeline.evaluate_frame(frame, log_if_granted=True)
                self._box_tracker.update_from_ai(frame, decision.boxes)
                with self._lock:
                    self._latest_decision = decision
                self._notify(decision)
            except Exception as exc:
                err_decision = AccessDecision(
                    status_text=MSG_NO_FACE,
                    state="idle",
                    color_bgr=COLOR_SLATE,
                    liveness_verdict="PENDING",
                    detail=f"Inference error: {exc}",
                )
                with self._lock:
                    self._latest_decision = err_decision
                self._notify(err_decision)
            finally:
                with self._lock:
                    self._busy = False
