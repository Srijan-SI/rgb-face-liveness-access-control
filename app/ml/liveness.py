"""
MiniFASNet RGB passive liveness / anti-spoofing module (`app/ml/liveness.py`).

Evaluates the Silent-Face-Anti-Spoofing (MiniFASNet) verdict on live RGB
detections to block printed photos, mobile screens, and video replay attacks.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.ml.detector import FaceDetection


@dataclass(slots=True)
class LivenessResult:
    """Structured MiniFASNet liveness verdict."""

    is_real: bool
    score: float
    verdict: str  # "REAL" | "SPOOF" | "BLOCKED (MULTIPLE FACES)" | "PENDING"


def evaluate_liveness(detection: FaceDetection) -> LivenessResult:
    """
    Validate MiniFASNet's liveness flag attached to a single RetinaFace detection.
    Any non-True `is_real` value is immediately classified as a spoof attack.
    """
    score = float(detection.antispoof_score or 0.0)
    if detection.is_real is True:
        return LivenessResult(is_real=True, score=score, verdict="REAL")
    return LivenessResult(is_real=False, score=score, verdict="SPOOF")
