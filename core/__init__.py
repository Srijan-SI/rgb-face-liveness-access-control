"""
Core biometric security package for RGB Webcam Office Access Control.

Modules:
  - core.config     : Centralized thresholds, camera defaults, and constants
  - core.detector   : RetinaFace detection, EMA box smoothing, fast tracking, HUD
  - core.liveness   : MiniFASNet RGB anti-spoofing verification
  - core.recognizer : CLAHE lighting normalization, ArcFace twin-safe matching,
                      adaptive template learning, and async inference engine
  - core.logger     : Thread-safe CSV audit logger with cooldown
"""

from core.config import AccessConfig
from core.detector import (
    MotionWakeDetector,
    SmoothBoxTracker,
    draw_box_badge,
    draw_hud_overlay,
    open_webcam,
)
from core.liveness import LivenessResult, evaluate_liveness
from core.logger import AuditLogger
from core.recognizer import (
    AccessDecision,
    AsyncInferenceWorker,
    BiometricAccessEngine,
    FaceRecognizer,
    MatchResult,
    apply_clahe_luminance,
    cosine_to_similarity_pct,
    list_registered_users,
    sanitize_person_name,
    validate_frame_for_registration,
)

__all__ = [
    "AccessConfig",
    "AccessDecision",
    "AsyncInferenceWorker",
    "AuditLogger",
    "BiometricAccessEngine",
    "FaceRecognizer",
    "LivenessResult",
    "MatchResult",
    "MotionWakeDetector",
    "SmoothBoxTracker",
    "apply_clahe_luminance",
    "cosine_to_similarity_pct",
    "draw_box_badge",
    "draw_hud_overlay",
    "evaluate_liveness",
    "list_registered_users",
    "open_webcam",
    "sanitize_person_name",
    "validate_frame_for_registration",
]
