"""Machine learning package for RGB Biometric Office Access Control."""

from app.ml.detector import (
    FaceDetection,
    MotionWakeDetector,
    SmoothBoxTracker,
    compute_sharpness,
    detect_faces,
    draw_box_badge,
    draw_hud_overlay,
    open_webcam,
    pad_face_box,
)
from app.ml.liveness import LivenessResult, evaluate_liveness
from app.ml.model_registry import MODEL_MANIFEST, get_manifest_status, preload_all_models
from app.ml.pipeline import (
    AccessDecision,
    AsyncInferenceWorker,
    BiometricPipeline,
    PerPersonCooldownTracker,
)
from app.ml.recognizer import (
    FaceRecognizer,
    MatchResult,
    TemplateRecord,
    apply_clahe_luminance,
    cosine_to_similarity_pct,
    list_registered_users,
    sanitize_person_name,
    validate_and_sanitize_name,
    validate_frame_for_registration,
)

__all__ = [
    "AccessDecision",
    "AsyncInferenceWorker",
    "BiometricPipeline",
    "FaceDetection",
    "FaceRecognizer",
    "LivenessResult",
    "MODEL_MANIFEST",
    "MatchResult",
    "MotionWakeDetector",
    "PerPersonCooldownTracker",
    "SmoothBoxTracker",
    "TemplateRecord",
    "apply_clahe_luminance",
    "compute_sharpness",
    "cosine_to_similarity_pct",
    "detect_faces",
    "draw_box_badge",
    "draw_hud_overlay",
    "evaluate_liveness",
    "get_manifest_status",
    "list_registered_users",
    "open_webcam",
    "pad_face_box",
    "preload_all_models",
    "sanitize_person_name",
    "validate_and_sanitize_name",
    "validate_frame_for_registration",
]
