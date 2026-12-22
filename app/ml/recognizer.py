"""
ArcFace 512-D embedding extraction with LAB-CLAHE lighting normalization,
strict twin-safe cosine separation (<= 0.54 + top-2 margin >= 0.10), Adaptive
Template Learning (cap 5/user), and hardened username input validation.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from deepface import DeepFace

from app.config import (
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID_SIZE,
    IMAGE_EXTENSIONS,
    INDEX_FILENAME,
    MODEL_NAME,
    REQUIRED_ANGLES,
    Settings,
)
from app.ml.detector import Box, compute_sharpness, detect_faces

# Strictly allow human name characters only (blocks path traversal, SQLi, XSS)
_VALID_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _-]{0,62}$")
_FORBIDDEN_SUBSTRINGS = ("..", "/", "\\", "<", ">", ";", "--", "/*", "*/", "'", '"', "\x00")


def validate_and_sanitize_name(raw_name: str) -> tuple[str | None, str | None]:
    """
    Strictly validate an employee name against path traversal, SQL injection,
    and XSS payloads, returning `(safe_folder_name, error_message)`.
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

    folder_name = re.sub(r"\s+", "_", cleaned).strip("_-")
    if not folder_name:
        return None, "Employee name must contain letters or numbers."
    return folder_name, None


def sanitize_person_name(raw_name: str) -> str:
    """Return safe folder name or empty string when invalid."""
    safe, _ = validate_and_sanitize_name(raw_name)
    return safe or ""


def folder_to_display_name(folder_name: str) -> str:
    return folder_name.replace("_", " ").strip()


def apply_clahe_luminance(
    bgr_image: np.ndarray,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid_size: tuple[int, int] = CLAHE_TILE_GRID_SIZE,
) -> np.ndarray:
    """Apply CLAHE strictly on the CIE LAB luminance channel to normalize lighting."""
    if bgr_image is None or bgr_image.size == 0:
        return bgr_image
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def compute_mean_luminance(bgr_image: np.ndarray) -> float:
    if bgr_image is None or bgr_image.size == 0:
        return 0.0
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    return float(np.mean(lab[:, :, 0]))


def extract_arcface_embedding(aligned_face_bgr: np.ndarray) -> np.ndarray:
    """Apply LAB-CLAHE normalization and extract a unit-length 512-D ArcFace vector."""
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
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom <= 1e-12:
        return 1.0
    similarity = float(np.dot(vec_a, vec_b) / denom)
    return float(max(0.0, min(2.0, 1.0 - similarity)))


def cosine_to_similarity_pct(distance: float | None) -> float | None:
    if distance is None:
        return None
    return round(max(0.0, min(100.0, (1.0 - float(distance)) * 100.0)), 1)


def has_registered_faces(db_dir: Path) -> bool:
    if not db_dir.exists():
        return False
    for path in db_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            return True
    return False


def clear_stale_caches(db_dir: Path) -> int:
    removed = 0
    if not db_dir.exists():
        return removed
    for pattern in ("*.npz", "*.pkl"):
        for cache_file in db_dir.glob(pattern):
            cache_file.unlink(missing_ok=True)
            removed += 1
    return removed


def list_registered_users(db_dir: Path) -> list[dict[str, Any]]:
    if not db_dir.exists():
        return []

    users: list[dict[str, Any]] = []
    for entry in sorted(db_dir.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        images = sorted(
            [
                f
                for f in entry.iterdir()
                if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
            ],
            key=lambda p: p.name.lower(),
        )
        if not images:
            continue
        stems = [img.stem.lower() for img in images]
        base_angles = [s for s in stems if s in REQUIRED_ANGLES]
        adaptive_count = sum(1 for s in stems if s.startswith("adaptive_"))
        users.append(
            {
                "folder": entry.name,
                "name": folder_to_display_name(entry.name),
                "angles": stems,
                "base_angles": base_angles,
                "adaptive_count": adaptive_count,
                "image_count": len(images),
                "complete": all(req in stems for req in REQUIRED_ANGLES),
            }
        )
    return users


def validate_frame_for_registration(
    frame: np.ndarray,
    check_liveness: bool = True,
    min_sharpness: float = 40.0,
    min_face_size_px: int = 75,
) -> tuple[bool, str, Box | None]:
    """Validate that an enrollment frame has 1 clear, well-sized, live face."""
    infer_frame, detections = detect_faces(frame, anti_spoofing=check_liveness)
    if not detections:
        return False, "No face detected. Center your face in good lighting.", None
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
            "SPOOF DETECTED - Enrollment requires a live person (no photos or screens).",
            det.box,
        )

    ix, iy, iw, ih = det.infer_box
    if iw < min_face_size_px or ih < min_face_size_px:
        return (
            False,
            "Face is too far away. Move slightly closer to the camera.",
            det.box,
        )

    face_crop = infer_frame[iy : iy + ih, ix : ix + iw]
    sharpness = compute_sharpness(face_crop)
    if min_sharpness > 0 and sharpness < min_sharpness:
        return (
            False,
            f"Image too blurry (sharpness {sharpness:.1f}). Hold still and retry.",
            det.box,
        )

    return True, "Clear live face verified!", det.box


@dataclass(slots=True)
class TemplateRecord:
    folder: str
    display_name: str
    rel_path: str
    embedding: np.ndarray
    mean_luminance: float


@dataclass(slots=True)
class MatchResult:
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
    Maintains the CLAHE-normalized ArcFace template gallery, enforces strict
    twin-safe matching (`<= 0.54` + top-2 distinct-person gap `>= 0.10`), and
    performs capped Adaptive Template Learning (up to 5 templates per user).
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._records: list[TemplateRecord] = []
        self._fingerprint: str = ""
        self._last_adaptive_save: dict[str, float] = {}
        self._lock = threading.Lock()

    @property
    def db_dir(self) -> Path:
        return self._settings.db_dir

    @property
    def index_path(self) -> Path:
        return self._settings.db_dir / INDEX_FILENAME

    def get_records_snapshot(self) -> list[TemplateRecord]:
        with self._lock:
            return list(self._records)

    def _scan_gallery_files(self) -> list[tuple[str, str, Path, str]]:
        db_dir = self._settings.db_dir
        if not db_dir.exists():
            return []
        entries: list[tuple[str, str, Path, str]] = []
        for path in sorted(db_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            rel = path.relative_to(db_dir)
            folder = rel.parts[0] if len(rel.parts) >= 2 else path.stem
            if folder.startswith("."):
                continue
            entries.append((folder, folder_to_display_name(folder), path, rel.as_posix()))
        return entries

    def _compute_fingerprint(
        self, files: list[tuple[str, str, Path, str]]
    ) -> str:
        parts: list[str] = []
        for _, _, path, rel_path in files:
            try:
                st = path.stat()
                parts.append(f"{rel_path}:{st.st_mtime_ns}:{st.st_size}")
            except OSError:
                continue
        return "|".join(parts)

    def _save_index_to_disk(
        self, records: list[TemplateRecord], fingerprint: str
    ) -> None:
        if not records:
            self.index_path.unlink(missing_ok=True)
            return
        self._settings.db_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.index_path,
            fingerprint=np.array(fingerprint),
            folders=np.array([r.folder for r in records]),
            display_names=np.array([r.display_name for r in records]),
            rel_paths=np.array([r.rel_path for r in records]),
            embeddings=np.stack([r.embedding for r in records], axis=0),
            luminances=np.array([r.mean_luminance for r in records], dtype=np.float32),
        )

    def _try_load_index_from_disk(
        self, expected_fingerprint: str
    ) -> list[TemplateRecord] | None:
        if not self.index_path.exists():
            return None
        try:
            data = np.load(self.index_path, allow_pickle=False)
            if str(data["fingerprint"].item()) != expected_fingerprint:
                return None
            return [
                TemplateRecord(
                    folder=str(f),
                    display_name=str(dn),
                    rel_path=str(rp),
                    embedding=np.asarray(emb, dtype=np.float32),
                    mean_luminance=float(lum),
                )
                for f, dn, rp, emb, lum in zip(
                    data["folders"].tolist(),
                    data["display_names"].tolist(),
                    data["rel_paths"].tolist(),
                    data["embeddings"],
                    data["luminances"].tolist(),
                )
            ]
        except Exception:
            return None

    def ensure_index_ready(self, force_rebuild: bool = False) -> int:
        files = self._scan_gallery_files()
        fingerprint = self._compute_fingerprint(files)

        with self._lock:
            if not force_rebuild and fingerprint == self._fingerprint and self._records:
                return len(self._records)

        if not files:
            with self._lock:
                self._records = []
                self._fingerprint = ""
            self.index_path.unlink(missing_ok=True)
            return 0

        if not force_rebuild:
            cached = self._try_load_index_from_disk(fingerprint)
            if cached is not None:
                with self._lock:
                    self._records = cached
                    self._fingerprint = fingerprint
                return len(cached)

        rebuilt: list[TemplateRecord] = []
        for folder, display_name, path, rel_path in files:
            img = cv2.imread(str(path))
            if img is None:
                continue
            _, dets = detect_faces(img, anti_spoofing=False)
            aligned = dets[0].aligned_face_bgr if dets else img
            try:
                emb = extract_arcface_embedding(aligned)
                lum = compute_mean_luminance(aligned)
                rebuilt.append(
                    TemplateRecord(
                        folder=folder,
                        display_name=display_name,
                        rel_path=rel_path,
                        embedding=emb,
                        mean_luminance=lum,
                    )
                )
            except Exception:
                continue

        self._save_index_to_disk(rebuilt, fingerprint)
        with self._lock:
            self._records = rebuilt
            self._fingerprint = fingerprint
        return len(rebuilt)

    def match_embedding(
        self,
        query_embedding: np.ndarray,
        strict_threshold: float | None = None,
        top2_margin: float | None = None,
    ) -> MatchResult:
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
            return MatchResult(is_match=False, detail="No registered templates indexed")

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
                detail=f"Best cosine {top1_dist:.4f} > threshold {threshold:.2f}",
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

    def maybe_learn_adaptive_template(
        self,
        folder: str,
        display_name: str,
        full_frame: np.ndarray,
        aligned_face_bgr: np.ndarray,
        embedding: np.ndarray,
        liveness_score: float,
        cosine_dist: float,
        now: float | None = None,
    ) -> tuple[Path, TemplateRecord] | None:
        """
        Save up to 2 adaptive lighting snapshots (total cap 5 templates/user)
        when liveness >= 0.95, cosine <= 0.38, and illumination shifted noticeably.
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

            person_dir = self._settings.db_dir / folder
            person_dir.mkdir(parents=True, exist_ok=True)
            existing_imgs = [
                f
                for f in person_dir.iterdir()
                if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
            ]
            if len(existing_imgs) >= self._settings.adaptive_max_templates:
                return None

            slot = 1
            while (person_dir / f"adaptive_{slot}.jpg").exists():
                slot += 1
            out_path = person_dir / f"adaptive_{slot}.jpg"
            if not cv2.imwrite(str(out_path), full_frame):
                return None

            rel_path = out_path.relative_to(self._settings.db_dir).as_posix()
            rec = TemplateRecord(
                folder=folder,
                display_name=display_name,
                rel_path=rel_path,
                embedding=embedding.astype(np.float32),
                mean_luminance=new_lum,
            )
            self._records.append(rec)
            self._last_adaptive_save[folder] = ts
            files = self._scan_gallery_files()
            self._fingerprint = self._compute_fingerprint(files)
            self._save_index_to_disk(self._records, self._fingerprint)
            return out_path, rec
