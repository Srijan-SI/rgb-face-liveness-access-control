"""
Explicit AI Model Registry (`app/ml/model_registry.py`).

Tracks every pre-trained open-source model used by the biometric pipeline
(names, tasks, sources, expected weights, thresholds, and auto-download status).
No binary model weights are committed to Git; DeepFace downloads and caches
verified open-source weights cleanly into `~/.deepface/weights/` on first run
or via `python scripts/download_models.py`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from deepface import DeepFace

from app.config import (
    DETECTOR_BACKEND,
    DISTANCE_METRIC,
    MODEL_NAME,
    SPOOF_MODEL_NAME,
    Settings,
)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Declarative specification for a pre-trained open-source model."""

    key: str
    display_name: str
    deepface_name: str
    task: str
    version: str
    source_repo: str
    expected_weight_globs: tuple[str, ...]
    purpose: str


MODEL_MANIFEST: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="detector",
        display_name="RetinaFace",
        deepface_name=DETECTOR_BACKEND,
        task="face_detector",
        version="InsightFace / retina-face 0.0.19",
        source_repo="https://github.com/deepinsight/insightface",
        expected_weight_globs=("retinaface*.h5",),
        purpose="High-accuracy face localization & strict single-person enforcement",
    ),
    ModelSpec(
        key="liveness",
        display_name="MiniFASNet (Silent-Face-Anti-Spoofing)",
        deepface_name=SPOOF_MODEL_NAME,
        task="spoofing",
        version="MiniFASNetV2 + MiniFASNetV1SE",
        source_repo="https://github.com/minivision-ai/Silent-Face-Anti-Spoofing",
        expected_weight_globs=("*MiniFASNet*", "*fasnet*"),
        purpose="RGB passive liveness detection blocking printed photos, screens, and replays",
    ),
    ModelSpec(
        key="recognizer",
        display_name="ArcFace (ResNet-100 / 512-D)",
        deepface_name=MODEL_NAME,
        task="facial_recognition",
        version="InsightFace ArcFace (cosine)",
        source_repo="https://github.com/deepinsight/insightface",
        expected_weight_globs=("arcface_weights*.h5",),
        purpose="512-D angular-margin face embeddings with CLAHE + twin-safe separation",
    ),
)


def get_weights_dir() -> Path:
    """Return the local DeepFace model weights cache directory."""
    home = os.getenv("DEEPFACE_HOME")
    base = Path(home).expanduser() if home else Path.home()
    return base / ".deepface" / "weights"


def _find_cached_weights(weights_dir: Path, globs: tuple[str, ...]) -> list[str]:
    if not weights_dir.exists():
        return []
    found: list[str] = []
    for pattern in globs:
        for match in sorted(weights_dir.glob(pattern)):
            if match.is_file() and match.stat().st_size > 0:
                found.append(match.name)
    return found


def get_manifest_status(settings: Settings | None = None) -> list[dict[str, Any]]:
    """Return structured metadata + local weight presence for every model."""
    weights_dir = get_weights_dir()
    items: list[dict[str, Any]] = []
    for spec in MODEL_MANIFEST:
        cached_files = _find_cached_weights(weights_dir, spec.expected_weight_globs)
        entry: dict[str, Any] = {
            "key": spec.key,
            "name": spec.display_name,
            "task": spec.task,
            "version": spec.version,
            "source": spec.source_repo,
            "purpose": spec.purpose,
            "weights_cached": len(cached_files) > 0,
            "cached_files": cached_files,
        }
        if spec.key == "recognizer" and settings is not None:
            entry["distance_metric"] = DISTANCE_METRIC
            entry["cosine_threshold"] = settings.strict_threshold
            entry["top2_margin"] = settings.top2_margin
        items.append(entry)
    return items


def preload_all_models() -> list[dict[str, Any]]:
    """
    Build all 3 DeepFace singleton models (ArcFace, RetinaFace, MiniFASNet) and
    run a lightweight warm-up pass so live inference has zero cold-start stutter.
    """
    for spec in MODEL_MANIFEST:
        DeepFace.build_model(spec.deepface_name, task=spec.task)

    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    try:
        DeepFace.extract_faces(
            img_path=dummy_frame,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False,
            anti_spoofing=True,
        )
    except Exception:
        pass

    try:
        DeepFace.represent(
            img_path=np.zeros((112, 112, 3), dtype=np.uint8),
            model_name=MODEL_NAME,
            detector_backend="skip",
            enforce_detection=False,
            align=False,
        )
    except Exception:
        pass

    return get_manifest_status()
