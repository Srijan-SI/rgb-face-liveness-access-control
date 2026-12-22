"""
Module Purpose:
    Zero-photo ArcFace 512-D biometric embedding extraction, LAB-CLAHE
    illumination normalization, strict twin-safe cosine matching (<= 0.54 with
    top-2 distinct-person separation >= 0.10), in-memory Adaptive Template
    Learning (capped at 5 vectors per user), and strict username input validation.

Invoked By:
    `app/ml/pipeline.py` (real-time inference), `app/services/access_service.py`
    (zero-photo enrollment and DB hydration), and `app/api/users.py`.

Dependencies & Data Flow:
    Processes aligned BGR crops strictly in RAM -> applies LAB-CLAHE on
    luminance channel -> computes unit-length 512-D ArcFace vector -> matches
    against in-memory `TemplateRecord` vectors hydrated from SQLAlchemy
    (`FaceEmbedding`). Raw facial images are never written to disk.

Configurable Parameters:
    `ARC_COSINE_THRESHOLD`, `TOP2_MARGIN_THRESHOLD`, `MIN_FACE_SIZE_PX`,
    `REGISTRATION_MIN_SHARPNESS`, `ADAPTIVE_LEARNING_ENABLED`,
    `ADAPTIVE_MAX_TEMPLATES`, `ADAPTIVE_MIN_LIVENESS`, `ADAPTIVE_MAX_COSINE`,
    `ADAPTIVE_MIN_LIGHTING_DELTA`, `ADAPTIVE_COOLDOWN_SEC`.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
from deepface import DeepFace

from app.config import (
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID_SIZE,
    MODEL_NAME,
    Settings,
)
from app.ml.detector import Box, FaceDetection, compute_sharpness, detect_faces

# Allow strictly benign human identifier characters; explicitly reject path traversal,
# SQL injection metacharacters, HTML/XSS brackets, and control bytes.
_VALID_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _-]{0,62}$")
_FORBIDDEN_SUBSTRINGS = ("..", "/", "\\", "<", ">", ";", "--", "/*", "*/", "'", '"', "\x00")


def validate_and_sanitize_name(raw_name: str) -> tuple[str | None, str | None]:
    """
    Validate and normalize an employee name into a canonical identifier.
    Returns `(canonical_key, error_message)` and rejects adversarial payloads.
    """
    if not isinstance(raw_name, str):
        return None, "Employee name must be a string."

    cleaned = " ".join(raw_name.strip().split())
    if not cleaned:
        return None, "Please provide a valid employee name."
    if len(cleaned) > 64:
        return None, "Employee name must be 64 characters or fewer."

    for token in _FORBIDDEN_SUBSTRINGS:
        if token in raw_name:
            return (
                None,
                "Invalid characters in employee name. Use letters, numbers, spaces, hyphens, or underscores only.",
            )

    if not _VALID_NAME_RE.match(cleaned):
        return (
            None,
            "Invalid employee name format. Use letters, numbers, spaces, hyphens, or underscores only.",
        )

    canonical = re.sub(r"\s+", "_", cleaned).strip("_-")
    if not canonical:
        return None, "Employee name must contain letters or numbers."
    return canonical, None


def folder_to_display_name(folder_name: str) -> str:
    """Convert canonical underscore key (`Jane_Doe`) back to display name (`Jane Doe`)."""
    return folder_name.replace("_", " ").strip()


def apply_clahe_luminance(
    bgr_image: np.ndarray,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid_size: tuple[int, int] = CLAHE_TILE_GRID_SIZE,
) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization exclusively to the
    CIE LAB luminance (`L`) channel, equalizing shadows and room lighting shifts
    without distorting skin chrominance (`A`, `B`).
    """
    if bgr_image is None or bgr_image.size == 0:
        return bgr_image
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def compute_mean_luminance(bgr_image: np.ndarray) -> float:
    """Compute mean CIE LAB luminance (0..255) for lighting-delta gating."""
    if bgr_image is None or bgr_image.size == 0:
        return 0.0
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    return float(np.mean(lab[:, :, 0]))


def extract_arcface_embedding(aligned_face_bgr: np.ndarray) -> np.ndarray:
    """Normalize aligned face illumination with LAB-CLAHE and extract a unit 512-D ArcFace vector."""
    normalized_bgr = apply_clahe_luminance(aligned_face_bgr)
    reps = DeepFace.represent(
        img_path=normalized_bgr,
        model_name=MODEL_NAME,
        detector_backend="skip",
        enforce_detection=False,
        align=False,
    )
    vec = np.asarray(reps[0]["embedding"], dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec = vec / norm
    return vec


def cosine_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine distance (`1 - cosine_similarity`) bounded to `[0.0, 2.0]`."""
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom <= 1e-12:
        return 1.0
    similarity = float(np.dot(vec_a, vec_b) / denom)
    return float(max(0.0, min(2.0, 1.0 - similarity)))


def cosine_to_similarity_pct(distance: float | None) -> float | None:
    """Map ArcFace cosine distance to an operator-facing 0.0-100.0% similarity metric."""
    if distance is None:
        return None
    return round(max(0.0, min(100.0, (1.0 - float(distance)) * 100.0)), 1)


def validate_frame_for_registration(
    frame: np.ndarray,
    check_liveness: bool = True,
    min_sharpness: float = 40.0,
    min_face_size_px: int = 75,
) -> tuple[bool, str, FaceDetection | None]:
    """
    Validate an enrollment frame strictly in RAM (single face, optional
    MiniFASNet liveness, minimum face geometry, and Laplacian sharpness) and
    return the aligned `FaceDetection` for immediate embedding extraction.
    """
    infer_frame, detections = detect_faces(frame, anti_spoofing=check_liveness)
    if not detections:
        return False, "No face detected. Center your face in uniform lighting.", None
    if len(detections) > 1:
        return (
            False,
            "MULTIPLE PEOPLE DETECTED - Ensure only one person is in frame.",
            None,
        )

    det = detections[0]
    if check_liveness and det.is_real is not True:
        return (
            False,
            "SPOOF DETECTED - Enrollment requires a live subject (no photos or screens).",
            None,
        )

    ix, iy, iw, ih = det.infer_box
    if iw < min_face_size_px or ih < min_face_size_px:
        return (
            False,
            "Face bounding box is below minimum resolution. Move closer to the camera.",
            None,
        )

    face_crop = infer_frame[iy : iy + ih, ix : ix + iw]
    sharpness = compute_sharpness(face_crop)
    if min_sharpness > 0 and sharpness < min_sharpness:
        return (
            False,
            f"Frame sharpness below threshold ({sharpness:.1f} < {min_sharpness:.1f}). Hold still and retry.",
            None,
        )

    return True, "Live facial geometry verified.", det


@dataclass(slots=True)
class TemplateRecord:
    """In-memory biometric template vector hydrated strictly from SQLAlchemy."""

    folder: str
    display_name: str
    angle: str
    template_key: str
    embedding: np.ndarray
    mean_luminance: float
    is_adaptive: bool = False


@dataclass(slots=True)
class MatchResult:
    """Result of twin-safe cosine comparison against all enrolled templates."""

    is_match: bool
    matched_name: str | None = None
    matched_folder: str | None = None
    best_distance: float | None = None
    similarity_pct: float | None = None
    second_name: str | None = None
    second_distance: float | None = None
    margin: float | None = None
    detail: str = ""


class FaceRecognizer:
    """
    Zero-photo in-memory gallery matcher hydrated from SQLAlchemy (`FaceEmbedding`).
    Enforces best-template cosine <= 0.54 AND top-2 distinct-person gap >= 0.10,
    and generates capped adaptive vector templates strictly in RAM (never writing images).
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._records: list[TemplateRecord] = []
        self._last_adaptive_save: dict[str, float] = {}
        self._lock = threading.Lock()

    def load_records(self, records: list[TemplateRecord]) -> int:
        """Replace the in-memory embedding gallery from database-hydrated records."""
        with self._lock:
            self._records = list(records)
            return len(self._records)

    def upsert_record(self, record: TemplateRecord) -> None:
        """Insert or update a single template vector in memory atomically."""
        with self._lock:
            self._records = [
                r for r in self._records if r.template_key != record.template_key
            ]
            self._records.append(record)

    def remove_user(self, folder_name: str) -> int:
        """Evict all in-memory templates belonging to `folder_name`."""
        with self._lock:
            before = len(self._records)
            self._records = [r for r in self._records if r.folder != folder_name]
            self._last_adaptive_save.pop(folder_name, None)
            return before - len(self._records)

    def has_templates(self) -> bool:
        with self._lock:
            return len(self._records) > 0

    def get_records_snapshot(self) -> list[TemplateRecord]:
        with self._lock:
            return list(self._records)

    def match_embedding(
        self,
        query_embedding: np.ndarray,
        strict_threshold: float | None = None,
        top2_margin: float | None = None,
    ) -> MatchResult:
        """
        Compare a CLAHE-normalized query vector against all stored templates.

        Security boundary:
          1. Top-1 person's best template distance must satisfy `<= 0.54`.
          2. When >= 2 distinct people are enrolled, the second closest person
             must be separated by at least `>= 0.10` cosine distance to prevent
             false acceptance between identical twins or close lookalikes.
        """
        threshold = (
            self._settings.strict_threshold
            if strict_threshold is None
            else strict_threshold
        )
        margin_req = (
            self._settings.top2_margin if top2_margin is None else top2_margin
        )

        with self._lock:
            records = list(self._records)

        if not records:
            return MatchResult(is_match=False, detail="No biometric templates enrolled")

        best_by_person: dict[str, tuple[str, float]] = {}
        for rec in records:
            dist = cosine_distance(query_embedding, rec.embedding)
            prev = best_by_person.get(rec.folder)
            if prev is None or dist < prev[1]:
                best_by_person[rec.folder] = (rec.display_name, dist)

        ranked = sorted(best_by_person.items(), key=lambda kv: kv[1][1])
        top1_folder, (top1_name, top1_dist) = ranked[0]
        sim_pct = cosine_to_similarity_pct(top1_dist)

        top2_name: str | None = None
        top2_dist: float | None = None
        margin: float | None = None
        if len(ranked) >= 2:
            _, (top2_name, top2_dist) = ranked[1]
            margin = top2_dist - top1_dist

        if top1_dist > threshold:
            return MatchResult(
                is_match=False,
                matched_name=top1_name,
                matched_folder=top1_folder,
                best_distance=top1_dist,
                similarity_pct=sim_pct,
                second_name=top2_name,
                second_distance=top2_dist,
                margin=margin,
                detail=f"Best cosine {top1_dist:.4f} exceeds threshold {threshold:.2f}",
            )

        if top2_dist is not None and margin is not None and margin < margin_req:
            return MatchResult(
                is_match=False,
                matched_name=top1_name,
                matched_folder=top1_folder,
                best_distance=top1_dist,
                similarity_pct=sim_pct,
                second_name=top2_name,
                second_distance=top2_dist,
                margin=margin,
                detail=(
                    f"Twin/lookalike ambiguity: {top1_name} ({top1_dist:.4f}) vs "
                    f"{top2_name} ({top2_dist:.4f}), gap {margin:.4f} < {margin_req:.2f}"
                ),
            )

        detail = f"CLAHE ArcFace cosine={top1_dist:.4f} (<= {threshold:.2f})"
        if top2_name is not None and top2_dist is not None and margin is not None:
            detail += f" | 2nd={top2_name}:{top2_dist:.4f} (gap {margin:.4f})"

        return MatchResult(
            is_match=True,
            matched_name=top1_name,
            matched_folder=top1_folder,
            best_distance=top1_dist,
            similarity_pct=sim_pct,
            second_name=top2_name,
            second_distance=top2_dist,
            margin=margin,
            detail=detail,
        )

    def maybe_create_adaptive_template(
        self,
        folder: str,
        display_name: str,
        aligned_face_bgr: np.ndarray,
        embedding: np.ndarray,
        liveness_score: float,
        cosine_dist: float,
        now: float | None = None,
    ) -> TemplateRecord | None:
        """
        Zero-Photo Adaptive Template Learning (capped at 5 templates/user):
        When an authorized subject passes with liveness >= 0.95 and cosine <= 0.38
        under a measurably different ambient luminance (>= 12.0 LAB delta), create
        an in-memory `TemplateRecord` (`adaptive_1` / `adaptive_2`) for database
        persistence without writing any image file to disk.
        """
        if not self._settings.adaptive_learning:
            return None
        if liveness_score < self._settings.adaptive_min_liveness:
            return None
        if cosine_dist > self._settings.adaptive_max_cosine:
            return None

        ts = time.monotonic() if now is None else now
        new_lum = compute_mean_luminance(aligned_face_bgr)

        with self._lock:
            last_save = self._last_adaptive_save.get(folder, -1e9)
            if ts - last_save < self._settings.adaptive_cooldown_sec:
                return None

            user_records = [r for r in self._records if r.folder == folder]
            if len(user_records) >= self._settings.adaptive_max_templates:
                return None

            if user_records:
                min_lum_delta = min(
                    abs(new_lum - r.mean_luminance) for r in user_records
                )
                if min_lum_delta < self._settings.adaptive_min_lighting_delta:
                    return None

            used_angles = {r.angle for r in user_records}
            slot = 1
            while f"adaptive_{slot}" in used_angles:
                slot += 1
            angle = f"adaptive_{slot}"
            template_key = f"{folder}/{angle}"

            rec = TemplateRecord(
                folder=folder,
                display_name=display_name,
                angle=angle,
                template_key=template_key,
                embedding=embedding.astype(np.float32),
                mean_luminance=new_lum,
                is_adaptive=True,
            )
            self._records.append(rec)
            self._last_adaptive_save[folder] = ts
            return rec


# Re-export Box type for downstream static typing convenience
__all__ = [
    "Box",
    "FaceRecognizer",
    "MatchResult",
    "TemplateRecord",
    "apply_clahe_luminance",
    "compute_mean_luminance",
    "cosine_distance",
    "cosine_to_similarity_pct",
    "extract_arcface_embedding",
    "folder_to_display_name",
    "validate_and_sanitize_name",
    "validate_frame_for_registration",
]
