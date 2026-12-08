"""
ArcFace biometric recognition module with:
  - CLAHE luminance-channel lighting normalization (register once, work every day)
  - Twin-safe matching (default cosine <= 0.54 + top-2 distinct-person gap >= 0.10)
  - Adaptive Template Learning (up to 5 templates per user: 3 base + 2 auto-learned)
  - Shared enrollment validation, user listing, and asynchronous inference engine
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from deepface import DeepFace

from core.config import (
    ADAPTIVE_COOLDOWN_SEC,
    ADAPTIVE_MIN_LIGHTING_DELTA,
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID_SIZE,
    COLOR_AMBER,
    COLOR_GREEN,
    COLOR_RED,
    COLOR_SLATE,
    DETECTOR_BACKEND,
    IMAGE_EXTENSIONS,
    INDEX_FILENAME,
    INFERENCE_HEIGHT,
    INFERENCE_WIDTH,
    MIN_FACE_SIZE_PX,
    MODEL_NAME,
    MSG_BLURRY_FRAME,
    MSG_MULTIPLE_PEOPLE,
    MSG_NO_FACE,
    MSG_NO_USERS,
    MSG_SETTLING,
    MSG_SPOOF_DETECTED,
    MSG_TWIN_MISMATCH,
    REGISTRATION_MIN_SHARPNESS,
    REQUIRED_ANGLES,
    AccessConfig,
)
from core.detector import (
    Box,
    FaceDetection,
    SmoothBoxTracker,
    compute_sharpness,
    detect_faces,
    preload_detector_model,
)
from core.liveness import LivenessResult, evaluate_liveness, preload_liveness_model
from core.logger import AuditLogger


# ---------------------------------------------------------------------------
# Lighting Normalization (CLAHE on LAB Luminance Channel)
# ---------------------------------------------------------------------------
def apply_clahe_luminance(
    bgr_image: np.ndarray,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid_size: tuple[int, int] = CLAHE_TILE_GRID_SIZE,
) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) strictly to
    the L (luminance) channel in CIE LAB color space so harsh shadows, warm/cool
    room bulbs, and daylight changes normalize cleanly without distorting color.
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
    """Return the average LAB luminance (0..255) of a BGR face crop."""
    if bgr_image is None or bgr_image.size == 0:
        return 0.0
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    return float(np.mean(lab[:, :, 0]))


# ---------------------------------------------------------------------------
# ArcFace Embedding Extraction & Cosine Metrics
# ---------------------------------------------------------------------------
def preload_recognition_model() -> None:
    """Pre-load ArcFace recognition weights into DeepFace's singleton cache."""
    DeepFace.build_model(MODEL_NAME)


def extract_arcface_embedding(aligned_face_bgr: np.ndarray) -> np.ndarray:
    """
    Normalize face illumination with LAB-CLAHE and compute a unit-length 512-D
    ArcFace embedding vector.
    """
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
    """Compute cosine distance (0 = identical, 1 = orthogonal) for unit vectors."""
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom <= 1e-12:
        return 1.0
    similarity = float(np.dot(vec_a, vec_b) / denom)
    return float(max(0.0, min(2.0, 1.0 - similarity)))


def cosine_to_similarity_pct(distance: float | None) -> float | None:
    """Convert ArcFace cosine distance into an intuitive 0-100% similarity score."""
    if distance is None:
        return None
    return round(max(0.0, min(100.0, (1.0 - float(distance)) * 100.0)), 1)


# ---------------------------------------------------------------------------
# Enrollment & User Database Helpers
# ---------------------------------------------------------------------------
def sanitize_person_name(raw_name: str) -> str:
    """Convert a user-provided full name into a safe folder identifier."""
    cleaned = raw_name.strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "", cleaned)
    return cleaned.strip("_-")


def folder_to_display_name(folder_name: str) -> str:
    return folder_name.replace("_", " ").strip()


def has_registered_faces(db_dir: Path) -> bool:
    """Return True if at least one authorized face image exists in `db_dir`."""
    if not db_dir.exists():
        return False
    for path in db_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            return True
    return False


def clear_stale_caches(db_dir: Path) -> int:
    """Remove cached `.npz` and `.pkl` embedding index files inside `db_dir`."""
    removed = 0
    if not db_dir.exists():
        return removed
    for pattern in ("*.npz", "*.pkl"):
        for cache_file in db_dir.glob(pattern):
            cache_file.unlink(missing_ok=True)
            removed += 1
    return removed


def list_registered_users(db_dir: Path) -> list[dict[str, Any]]:
    """List currently enrolled users, base angles, and adaptive templates."""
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
    min_sharpness: float = REGISTRATION_MIN_SHARPNESS,
) -> tuple[bool, str, Box | None]:
    """
    Validate that an enrollment frame contains exactly one clear, well-sized
    (and optionally live) face using RetinaFace + MiniFASNet.
    """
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
    if iw < MIN_FACE_SIZE_PX or ih < MIN_FACE_SIZE_PX:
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


# ---------------------------------------------------------------------------
# Twin-Safe CLAHE ArcFace Recognizer + Adaptive Template Learner
# ---------------------------------------------------------------------------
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
    Maintains a CLAHE-normalized ArcFace embedding gallery over
    `authorized_faces/<person_name>/`, enforces twin-safe thresholding + top-2
    margin separation, and supports capped Adaptive Template Learning.
    """

    def __init__(self, config: AccessConfig) -> None:
        self._config = config
        self._records: list[TemplateRecord] = []
        self._fingerprint: str = ""
        self._last_adaptive_save: dict[str, float] = {}
        self._lock = threading.Lock()

    @property
    def db_dir(self) -> Path:
        return self._config.db_dir

    @property
    def index_path(self) -> Path:
        return self._config.db_dir / INDEX_FILENAME

    def _scan_gallery_files(self) -> list[tuple[str, str, Path, str]]:
        """Return sorted list of `(folder, display_name, full_path, rel_path)`."""
        db_dir = self._config.db_dir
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
            entries.append(
                (folder, folder_to_display_name(folder), path, rel.as_posix())
            )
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
        self._config.db_dir.mkdir(parents=True, exist_ok=True)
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
            folders = data["folders"].tolist()
            display_names = data["display_names"].tolist()
            rel_paths = data["rel_paths"].tolist()
            embeddings = data["embeddings"]
            luminances = data["luminances"].tolist()
            return [
                TemplateRecord(
                    folder=str(f),
                    display_name=str(dn),
                    rel_path=str(rp),
                    embedding=np.asarray(emb, dtype=np.float32),
                    mean_luminance=float(lum),
                )
                for f, dn, rp, emb, lum in zip(
                    folders, display_names, rel_paths, embeddings, luminances
                )
            ]
        except Exception:
            return None

    def ensure_index_ready(self, force_rebuild: bool = False) -> int:
        """
        Load or build CLAHE-normalized ArcFace embeddings for all images in
        `authorized_faces/`. Returns total indexed template count.
        """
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
        """
        Compare a CLAHE-normalized query ArcFace embedding against all indexed
        user templates, enforcing best-template cosine <= 0.54 and top-2
        distinct-person gap >= 0.10.
        """
        threshold = (
            self._config.strict_threshold
            if strict_threshold is None
            else strict_threshold
        )
        margin_req = (
            self._config.top2_margin if top2_margin is None else top2_margin
        )

        with self._lock:
            records = list(self._records)

        if not records:
            return MatchResult(is_match=False, detail="No registered templates indexed")

        # Group by distinct registered person, keeping each person's best template distance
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

        # 1. Lighting-invariant ArcFace cosine threshold (default <= 0.54)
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

        # 2. Strict top-2 distinct-person separation (default gap >= 0.10)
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
    ) -> Path | None:
        """
        Adaptive Template Learning (capped at 5 templates per user):
        When an authorized user passes with high liveness (>= 0.95) and strong
        match (cosine <= 0.38) under noticeably new lighting, automatically save
        up to 2 additional reference snapshots (`adaptive_1.jpg`, `adaptive_2.jpg`)
        and append their embeddings to the gallery index.
        """
        if not self._config.adaptive_learning:
            return None
        if liveness_score < self._config.adaptive_min_liveness:
            return None
        if cosine_dist > self._config.adaptive_max_cosine:
            return None

        ts = time.monotonic() if now is None else now
        new_lum = compute_mean_luminance(aligned_face_bgr)

        with self._lock:
            last_save = self._last_adaptive_save.get(folder, -1e9)
            if ts - last_save < ADAPTIVE_COOLDOWN_SEC:
                return None

            user_records = [r for r in self._records if r.folder == folder]
            if len(user_records) >= self._config.adaptive_max_templates:
                return None

            # Require a meaningful lighting difference from existing templates
            if user_records:
                min_lum_delta = min(
                    abs(new_lum - r.mean_luminance) for r in user_records
                )
                if min_lum_delta < ADAPTIVE_MIN_LIGHTING_DELTA:
                    return None

            person_dir = self._config.db_dir / folder
            person_dir.mkdir(parents=True, exist_ok=True)

            # Pick next available adaptive_N.jpg slot
            existing_imgs = [
                f
                for f in person_dir.iterdir()
                if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
            ]
            if len(existing_imgs) >= self._config.adaptive_max_templates:
                return None

            slot = 1
            while (person_dir / f"adaptive_{slot}.jpg").exists():
                slot += 1
            out_path = person_dir / f"adaptive_{slot}.jpg"
            if not cv2.imwrite(str(out_path), full_frame):
                return None

            rel_path = out_path.relative_to(self._config.db_dir).as_posix()
            self._records.append(
                TemplateRecord(
                    folder=folder,
                    display_name=display_name,
                    rel_path=rel_path,
                    embedding=embedding.astype(np.float32),
                    mean_luminance=new_lum,
                )
            )
            self._last_adaptive_save[folder] = ts
            files = self._scan_gallery_files()
            self._fingerprint = self._compute_fingerprint(files)
            self._save_index_to_disk(self._records, self._fingerprint)
            return out_path


# ---------------------------------------------------------------------------
# Unified Access Decision & 4-Stage Biometric Pipeline
# ---------------------------------------------------------------------------
@dataclass
class AccessDecision:
    """Full biometric verdict returned for both HUD rendering and JSON APIs."""

    status_text: str
    state: str                       # "granted" | "denied" | "warning" | "idle"
    color_bgr: tuple[int, int, int]
    granted: bool = False
    matched_name: str | None = None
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


class BiometricAccessEngine:
    """
    Thread-safe orchestrator executing all 4 security rules end-to-end:
      1. Single-Person Entry Only (RetinaFace)
      2. RGB Liveness / Anti-Spoofing (MiniFASNet)
      3. CLAHE-Normalized ArcFace Twin-Safe Recognition (cosine <= 0.54, gap >= 0.10)
      4. Adaptive Template Learning + 15-Second Per-Person Cooldown CSV Audit Logging
    """

    def __init__(self, config: AccessConfig) -> None:
        self.config = config
        self.model_lock = threading.Lock()
        self.recognizer = FaceRecognizer(config)
        self.audit_logger = AuditLogger(
            log_path=config.log_file, cooldown_sec=config.cooldown_sec
        )

    def preload_models(self) -> None:
        """Pre-load ArcFace, RetinaFace, MiniFASNet, warm up graphs, and build gallery index."""
        print("Pre-loading open-source biometric models (first run downloads weights)...")
        t0 = time.monotonic()

        with self.model_lock:
            print("  [1/4] Loading ArcFace recognition model...")
            preload_recognition_model()

            print("  [2/4] Loading RetinaFace detector & MiniFASNet anti-spoofing...")
            preload_detector_model()
            preload_liveness_model()

            print("  [3/4] Warming up inference graphs...")
            dummy = np.zeros((INFERENCE_HEIGHT, INFERENCE_WIDTH, 3), dtype=np.uint8)
            try:
                detect_faces(dummy, anti_spoofing=True)
            except Exception:
                pass
            try:
                extract_arcface_embedding(np.zeros((112, 112, 3), dtype=np.uint8))
            except Exception:
                pass

            print("  [4/4] Indexing CLAHE-normalized ArcFace templates...")
            count = self.recognizer.ensure_index_ready(force_rebuild=False)

        print(
            f"Models ready in {time.monotonic() - t0:.1f}s "
            f"({count} indexed face template(s)).\n"
        )

    def refresh_database(self) -> int:
        """Clear stale caches and rebuild the CLAHE ArcFace gallery index safely."""
        with self.model_lock:
            clear_stale_caches(self.config.db_dir)
            return self.recognizer.ensure_index_ready(force_rebuild=True)

    def evaluate_frame(
        self, frame: np.ndarray, log_if_granted: bool = True
    ) -> AccessDecision:
        """Run the full 4-rule security pipeline on a single RGB BGR frame."""
        with self.model_lock:
            infer_frame, detections = detect_faces(frame, anti_spoofing=True)

            if not detections:
                if not has_registered_faces(self.config.db_dir):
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

            # Rule 1: Single-Person Entry Only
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
            liveness: LivenessResult = evaluate_liveness(det)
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

            # Empty database check (after liveness so spoof alerts still trigger)
            if not has_registered_faces(self.config.db_dir):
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

            # Focus / Sharpness Gate (prevent blurry motion frames causing false alerts)
            if self.config.min_sharpness > 0:
                ix, iy, iw, ih = det.infer_box
                crop = infer_frame[iy : iy + ih, ix : ix + iw]
                sharpness = compute_sharpness(crop)
                if sharpness < self.config.min_sharpness:
                    return AccessDecision(
                        status_text=MSG_BLURRY_FRAME,
                        state="warning",
                        color_bgr=COLOR_AMBER,
                        granted=False,
                        liveness_verdict=liveness.verdict,
                        antispoof_score=liveness.score,
                        detail=(
                            f"Blurry frame skipped (sharpness={sharpness:.1f} < "
                            f"{self.config.min_sharpness:.1f})"
                        ),
                        boxes=boxes,
                    )

            # Rule 3: CLAHE-Normalized ArcFace Twin-Safe Recognition
            self.recognizer.ensure_index_ready(force_rebuild=False)
            query_embedding = extract_arcface_embedding(det.aligned_face_bgr)
            match = self.recognizer.match_embedding(query_embedding)

            if match.is_match and match.matched_name and match.best_distance is not None:
                adaptive_path = None
                if match.matched_folder:
                    adaptive_path = self.recognizer.maybe_learn_adaptive_template(
                        folder=match.matched_folder,
                        display_name=match.matched_name,
                        full_frame=frame,
                        aligned_face_bgr=det.aligned_face_bgr,
                        embedding=query_embedding,
                        liveness_score=liveness.score,
                        cosine_dist=match.best_distance,
                    )

                # Rule 4: Access Logging with strict 15-second per-person cooldown
                cooldown_rem = 0.0
                cooldown_exp: float | None = None
                if log_if_granted:
                    logged, cooldown_rem, cooldown_exp = self.audit_logger.record_grant(
                        name=match.matched_name,
                        distance_score=match.best_distance,
                        status="ACCESS GRANTED",
                    )
                    if logged:
                        print(
                            f"[ACCESS GRANTED] Welcome {match.matched_name} "
                            f"(cosine={match.best_distance:.4f}, liveness={liveness.score:.2f})"
                        )
                else:
                    cooldown_rem = self.audit_logger.cooldown_remaining(match.matched_name)
                    if cooldown_rem > 0:
                        cooldown_exp = time.monotonic() + cooldown_rem

                extra = " | Adaptive template learned" if adaptive_path else ""
                return AccessDecision(
                    status_text=f"ACCESS GRANTED - Welcome {match.matched_name}",
                    state="granted",
                    color_bgr=COLOR_GREEN,
                    granted=True,
                    matched_name=match.matched_name,
                    distance_score=match.best_distance,
                    similarity_pct=match.similarity_pct,
                    liveness_verdict=liveness.verdict,
                    antispoof_score=liveness.score,
                    detail=f"Live ({liveness.score:.2f}) | {match.detail}{extra}",
                    boxes=boxes,
                    adaptive_saved=adaptive_path is not None,
                    cooldown_remaining_sec=cooldown_rem,
                    cooldown_expires_at=cooldown_exp,
                )

            return AccessDecision(
                status_text=MSG_TWIN_MISMATCH,
                state="denied",
                color_bgr=COLOR_RED,
                granted=False,
                matched_name=match.matched_name,
                distance_score=match.best_distance,
                similarity_pct=match.similarity_pct,
                liveness_verdict=liveness.verdict,
                antispoof_score=liveness.score,
                detail=f"Live ({liveness.score:.2f}) | {match.detail}",
                boxes=boxes,
            )


class AsyncInferenceWorker:
    """
    Non-blocking background worker thread executing `BiometricAccessEngine`
    asynchronously while keeping the 30+ FPS camera feed & EMA box tracker fluid.
    """

    def __init__(
        self,
        engine: BiometricAccessEngine,
        box_tracker: SmoothBoxTracker,
        on_update: Callable[[AccessDecision], None] | None = None,
    ) -> None:
        self._engine = engine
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
        """Start (or cleanly restart) the background inference daemon thread."""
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
        """Stop the background inference thread cleanly."""
        self._stop_event.set()
        self._frame_ready.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        with self._lock:
            self._pending_frame = None
            self._busy = False

    def submit(self, frame: np.ndarray) -> bool:
        """Submit a frame copy if idle; immediately drops if busy (no queue lag)."""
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

    def _notify_update(self, decision: AccessDecision) -> None:
        if self._on_update is not None:
            try:
                self._on_update(decision)
            except Exception:
                pass

    def set_decision(self, decision: AccessDecision) -> None:
        """Publish telemetry from external sources (WebRTC, standby, camera toggle)."""
        with self._lock:
            self._latest_decision = decision
        self._notify_update(decision)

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
                decision = self._engine.evaluate_frame(frame, log_if_granted=True)
                self._box_tracker.update_from_ai(frame, decision.boxes)
                with self._lock:
                    self._latest_decision = decision
                self._notify_update(decision)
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
                self._notify_update(err_decision)
            finally:
                with self._lock:
                    self._busy = False
