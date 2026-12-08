"""
MiniFASNet RGB anti-spoofing (liveness detection) module.

Uses the pre-trained Silent-Face-Anti-Spoofing (MiniFASNet) network bundled
in DeepFace to block printed photos, phone/tablet screens, and video replays
from standard RGB webcams without requiring depth or IR sensors.
"""

from __future__ import annotations

from dataclasses import dataclass

from deepface import DeepFace

from core.config import SPOOF_MODEL_NAME
from core.detector import FaceDetection


@dataclass(slots=True)
class LivenessResult:
    """Structured liveness verdict produced from MiniFASNet RGB anti-spoofing."""

    is_real: bool
    score: float
    verdict: str  # "REAL" | "SPOOF" | "BLOCKED (MULTIPLE FACES)" | "PENDING"


def preload_liveness_model() -> None:
    """Pre-load MiniFASNet anti-spoofing weights into DeepFace's singleton cache."""
    DeepFace.build_model(SPOOF_MODEL_NAME, task="spoofing")


def evaluate_liveness(detection: FaceDetection) -> LivenessResult:
    """
    Evaluate the MiniFASNet anti-spoofing result attached to a single
    RetinaFace detection. Any non-True `is_real` value is treated as a spoof.
    """
    score = float(detection.antispoof_score or 0.0)
    if detection.is_real is True:
        return LivenessResult(is_real=True, score=score, verdict="REAL")
    return LivenessResult(is_real=False, score=score, verdict="SPOOF")
