"""
Module Purpose:
    Centralized, environment-driven runtime configuration loader (`Settings`)
    and immutable biometric/UI protocol constants. Enforces strict separation
    of secrets and deployment parameters from application source code.

Invoked By:
    `app/__init__.py`, `app.py`, `wsgi.py`, `app/services/access_service.py`,
    `app/ml/*`, `app/api/*`, and automated tests in `tests/`.

Dependencies & Data Flow:
    Reads `.env` at repository root via `python-dotenv` (without overriding
    explicit OS environment variables), normalizes `DATABASE_URL` for
    SQLAlchemy 2.x (SQLite or PostgreSQL), and exposes a typed `Settings`
    dataclass consumed across all application layers.

Configurable Parameters:
    APP_ENV, SECRET_KEY, ADMIN_API_KEY, EMBEDDING_ENCRYPTION_KEY, HOST, PORT,
    MAX_UPLOAD_MB, DATABASE_URL, DEVICE_NODE_ID, DEVICE_LOCATION,
    ARC_COSINE_THRESHOLD, TOP2_MARGIN_THRESHOLD, MIN_FACE_SHARPNESS,
    REGISTRATION_MIN_SHARPNESS, MIN_FACE_SIZE_PX, COOLDOWN_SEC,
    ADAPTIVE_LEARNING_ENABLED, ADAPTIVE_MAX_TEMPLATES, ADAPTIVE_MIN_LIVENESS,
    ADAPTIVE_MAX_COSINE, ADAPTIVE_MIN_LIGHTING_DELTA, ADAPTIVE_COOLDOWN_SEC,
    CAMERA_INDEX, FRAME_SKIP, WARMUP_FRAMES, INFERENCE_WIDTH, INFERENCE_HEIGHT,
    TARGET_FPS, MOTION_DIFF_THRESHOLD, MOTION_MIN_RATIO, IDLE_STANDBY_SEC,
    BOX_EMA_ALPHA, BOX_VERTICAL_PADDING_RATIO, BOX_HORIZONTAL_PADDING_RATIO,
    BOX_STALE_TIMEOUT_SEC.
"""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Resolve repository root dynamically to avoid machine-specific filesystem paths.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load local `.env` if present while preserving container/shell environment overrides.
load_dotenv(PROJECT_ROOT / ".env", override=False)

# ---------------------------------------------------------------------------
# Pre-Trained Model Identifiers & Signal-Processing Constants
# ---------------------------------------------------------------------------
MODEL_NAME = "ArcFace"
DETECTOR_BACKEND = "retinaface"
DISTANCE_METRIC = "cosine"
SPOOF_MODEL_NAME = "Fasnet"

# LAB-CLAHE parameters chosen to normalize ambient illumination without amplifying sensor noise.
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)

# macOS Continuity Camera frequently binds index 0; probe built-in index 1 first.
CAMERA_FALLBACK_ORDER = (1, 0, 2)
JPEG_QUALITY = 84

# ---------------------------------------------------------------------------
# Three-Pose Enrollment Protocol
# ---------------------------------------------------------------------------
CAPTURE_ANGLES: tuple[tuple[str, str], ...] = (
    ("front", "Look straight at the camera"),
    ("left", "Turn your head slightly left (~20-30 deg)"),
    ("right", "Turn your head slightly right (~20-30 deg)"),
)
REQUIRED_ANGLES: tuple[str, ...] = tuple(angle for angle, _ in CAPTURE_ANGLES)

# ---------------------------------------------------------------------------
# Canonical Security Gate Status Messages
# ---------------------------------------------------------------------------
MSG_MULTIPLE_PEOPLE = "MULTIPLE PEOPLE DETECTED - ONE PERSON AT A TIME"
MSG_SPOOF_DETECTED = "SPOOF DETECTED - ACCESS DENIED"
MSG_TWIN_MISMATCH = "IMPOSTOR / TWIN MISMATCH - ACCESS DENIED"
MSG_NO_FACE = "NO FACE DETECTED - LOOK AT THE CAMERA"
MSG_STANDBY = "STANDBY - Awaiting Subject"
MSG_SETTLING = "CALIBRATING CAMERA - HOLD STILL..."
MSG_BLURRY_FRAME = "HOLD STILL - FOCUSING..."
MSG_NO_USERS = "NO REGISTERED USERS - REGISTER VIA DASHBOARD"
MSG_CAMERA_OFF = "WEBCAM IS OFF - Camera Paused"

# OpenCV BGR Color Palette aligned with the web dashboard theme.
COLOR_RED = (68, 68, 239)      # Crimson (#EF4444)
COLOR_GREEN = (129, 185, 16)   # Emerald (#10B981)
COLOR_AMBER = (11, 158, 245)   # Amber (#F59E0B)
COLOR_SLATE = (184, 163, 148)  # Muted Slate
COLOR_WHITE = (249, 245, 241)
COLOR_DARK = (30, 23, 15)      # Deep Slate (#0F172A)


def _env_str(key: str, default: str) -> str:
    """Read a trimmed string environment variable with fallback default."""
    val = os.getenv(key)
    return val.strip() if val is not None and val.strip() != "" else default


def _env_optional_str(key: str) -> str | None:
    """Read an optional secret environment variable, treating placeholders as unset."""
    val = os.getenv(key)
    if val is None:
        return None
    stripped = val.strip()
    if not stripped or stripped.startswith("change-me"):
        return None
    return stripped


def _env_int(key: str, default: int) -> int:
    """Parse an integer environment variable safely, falling back on malformed values."""
    val = os.getenv(key)
    if val is None or val.strip() == "":
        return default
    try:
        return int(val.strip())
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    """Parse a float environment variable safely, falling back on malformed values."""
    val = os.getenv(key)
    if val is None or val.strip() == "":
        return default
    try:
        return float(val.strip())
    except ValueError:
        return default


def _env_bool(key: str, default: bool) -> bool:
    """Parse a boolean environment flag (`true`/`1`/`yes`/`on`)."""
    val = os.getenv(key)
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def normalize_database_url(raw_url: str) -> str:
    """
    Normalize database connection URIs for SQLAlchemy 2.x compatibility.

    Converts legacy `postgres://` and un-drivered `postgresql://` URIs to
    `postgresql+psycopg2://` and resolves relative SQLite filenames against
    `PROJECT_ROOT` so behavior is independent of current working directory.
    """
    url = raw_url.strip()
    if url.startswith("postgres://"):
        return "postgresql+psycopg2://" + url[len("postgres://") :]
    if url.startswith("postgresql://") and "+psycopg2" not in url:
        return "postgresql+psycopg2://" + url[len("postgresql://") :]
    if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
        rel = url[len("sqlite:///") :]
        if rel != ":memory:":
            abs_db = (PROJECT_ROOT / rel).resolve()
            return f"sqlite:///{abs_db.as_posix()}"
    return url


@dataclass(slots=True)
class Settings:
    """Strongly typed runtime configuration shared across all service layers."""

    # Runtime & security credentials (loaded exclusively from `.env` / process env)
    app_env: str = "development"
    secret_key: str = field(default_factory=lambda: secrets.token_hex(32))
    admin_api_key: str | None = None
    embedding_encryption_key: str | None = None
    host: str = "0.0.0.0"  # noqa: S104  # Intentional LAN/container bind; override via HOST in .env
    port: int = 5001
    max_upload_mb: int = 24

    # Database connection (SQLite local default; PostgreSQL in multi-node production)
    database_url: str = "sqlite:///access_control.db"

    # Edge / IoT node metadata for distributed multi-door telemetry
    device_node_id: str = "edge-node-01"
    device_location: str = "Main Office Entrance"

    # Biometric matching & quality thresholds
    # 0.54 balances daily illumination/attire variance with CLAHE normalization;
    # top2_margin >= 0.10 enforces strict separation between identical twins/lookalikes.
    strict_threshold: float = 0.54
    top2_margin: float = 0.10
    min_sharpness: float = 30.0
    registration_min_sharpness: float = 40.0
    min_face_size_px: int = 75
    cooldown_sec: float = 15.0

    # In-memory & database Adaptive Template Learning (zero images written to disk)
    adaptive_learning: bool = True
    adaptive_max_templates: int = 5
    adaptive_min_liveness: float = 0.95
    adaptive_max_cosine: float = 0.38
    adaptive_min_lighting_delta: float = 12.0
    adaptive_cooldown_sec: float = 30.0

    # Video pipeline, motion wake-up & EMA bounding-box smoothing
    camera_index: int = 1
    frame_skip: int = 6
    warmup_frames: int = 10
    inference_width: int = 640
    inference_height: int = 480
    target_fps: int = 30
    motion_diff_threshold: int = 20
    motion_min_ratio: float = 0.008
    idle_standby_sec: float = 3.0
    box_ema_alpha: float = 0.35
    box_vertical_padding_ratio: float = 0.15
    box_horizontal_padding_ratio: float = 0.06
    box_stale_timeout_sec: float = 1.2

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        """Construct `Settings` from environment variables with optional keyword overrides."""
        raw_secret = _env_optional_str("SECRET_KEY") or secrets.token_hex(32)
        raw_db_url = _env_str("DATABASE_URL", "sqlite:///access_control.db")

        data = {
            "app_env": _env_str("APP_ENV", "development"),
            "secret_key": raw_secret,
            "admin_api_key": _env_optional_str("ADMIN_API_KEY"),
            "embedding_encryption_key": _env_optional_str("EMBEDDING_ENCRYPTION_KEY"),
            "host": _env_str("HOST", "0.0.0.0"),  # noqa: S104  # Controlled via HOST env var
            "port": _env_int("PORT", 5001),
            "max_upload_mb": _env_int("MAX_UPLOAD_MB", 24),
            "database_url": normalize_database_url(raw_db_url),
            "device_node_id": _env_str("DEVICE_NODE_ID", "edge-node-01"),
            "device_location": _env_str("DEVICE_LOCATION", "Main Office Entrance"),
            "strict_threshold": _env_float("ARC_COSINE_THRESHOLD", 0.54),
            "top2_margin": _env_float("TOP2_MARGIN_THRESHOLD", 0.10),
            "min_sharpness": _env_float("MIN_FACE_SHARPNESS", 30.0),
            "registration_min_sharpness": _env_float("REGISTRATION_MIN_SHARPNESS", 40.0),
            "min_face_size_px": _env_int("MIN_FACE_SIZE_PX", 75),
            "cooldown_sec": _env_float("COOLDOWN_SEC", 15.0),
            "adaptive_learning": _env_bool("ADAPTIVE_LEARNING_ENABLED", True),
            "adaptive_max_templates": _env_int("ADAPTIVE_MAX_TEMPLATES", 5),
            "adaptive_min_liveness": _env_float("ADAPTIVE_MIN_LIVENESS", 0.95),
            "adaptive_max_cosine": _env_float("ADAPTIVE_MAX_COSINE", 0.38),
            "adaptive_min_lighting_delta": _env_float("ADAPTIVE_MIN_LIGHTING_DELTA", 12.0),
            "adaptive_cooldown_sec": _env_float("ADAPTIVE_COOLDOWN_SEC", 30.0),
            "camera_index": _env_int("CAMERA_INDEX", 1),
            "frame_skip": _env_int("FRAME_SKIP", 6),
            "warmup_frames": _env_int("WARMUP_FRAMES", 10),
            "inference_width": _env_int("INFERENCE_WIDTH", 640),
            "inference_height": _env_int("INFERENCE_HEIGHT", 480),
            "target_fps": _env_int("TARGET_FPS", 30),
            "motion_diff_threshold": _env_int("MOTION_DIFF_THRESHOLD", 20),
            "motion_min_ratio": _env_float("MOTION_MIN_RATIO", 0.008),
            "idle_standby_sec": _env_float("IDLE_STANDBY_SEC", 3.0),
            "box_ema_alpha": _env_float("BOX_EMA_ALPHA", 0.35),
            "box_vertical_padding_ratio": _env_float("BOX_VERTICAL_PADDING_RATIO", 0.15),
            "box_horizontal_padding_ratio": _env_float("BOX_HORIZONTAL_PADDING_RATIO", 0.06),
            "box_stale_timeout_sec": _env_float("BOX_STALE_TIMEOUT_SEC", 1.2),
        }
        for key, value in overrides.items():
            if key in data:
                if key == "database_url" and value is not None:
                    data[key] = normalize_database_url(str(value))
                elif value is not None or key in ("admin_api_key", "embedding_encryption_key"):
                    data[key] = value
        return cls(**data)
