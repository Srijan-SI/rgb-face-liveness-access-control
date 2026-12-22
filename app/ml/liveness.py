"""
Module Purpose:
    Passive RGB anti-spoofing (liveness detection) evaluator wrapping the
    MiniFASNet verdict returned by DeepFace's Silent-Face-Anti-Spoofing model.

Invoked By:
    `app/ml/pipeline.py` prior to any facial recognition lookup (Rule 2).

Dependencies & Data Flow:
    Inspects `FaceDetection.is_real` and `FaceDetection.antispoof_score` from
    `app/ml/detector.py` and emits a strict `LivenessResult` (`REAL` or `SPOOF`).
    Any non-True `is_real` state blocks downstream ArcFace matching.

Configurable Parameters:
    None (pre-trained MiniFASNet classification boundary is fixed upstream).
"""

from __future__ import annotations

from dataclasses import dataclass

from app.ml.detector import FaceDetection


@dataclass(slots=True)
class LivenessResult:
    """Structured passive RGB liveness verdict."""

    is_real: bool
    score: float
    verdict: str  # "REAL" | "SPOOF" | "BLOCKED (MULTIPLE FACES)" | "PENDING"


def evaluate_liveness(detection: FaceDetection) -> LivenessResult:
    """
    Validate MiniFASNet's liveness output for a single RetinaFace detection.
    Enforces fail-closed semantics: only an explicit boolean `True` passes.
    """
    score = float(detection.antispoof_score or 0.0)
    if detection.is_real is True:
        return LivenessResult(is_real=True, score=score, verdict="REAL")
    return LivenessResult(is_real=False, score=score, verdict="SPOOF")
