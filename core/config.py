"""
Centralized configuration, thresholds, camera defaults, and security constants
for the RGB Webcam Office Access Control platform.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths & Supported Media
# ---------------------------------------------------------------------------
AUTHORIZED_FACES_DIR = Path("authorized_faces")
ACCESS_LOG_PATH = Path("access_log.csv")
INDEX_FILENAME = "arcface_clahe_index.npz"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ---------------------------------------------------------------------------
# Pre-Trained Open-Source Model Names (DeepFace)
# ---------------------------------------------------------------------------
MODEL_NAME = "ArcFace"
DETECTOR_BACKEND = "retinaface"
DISTANCE_METRIC = "cosine"
SPOOF_MODEL_NAME = "Fasnet"

# ---------------------------------------------------------------------------
# Lighting-Invariant & Twin-Safe Recognition Thresholds
# ---------------------------------------------------------------------------
# Default ArcFace cosine distance ceiling (DeepFace raw default is 0.68).
# With CLAHE luminance normalization, 0.54 recognizes registered users reliably
# across different days, outfits, and lighting conditions while top-2 margin
# (>= 0.10) rejects identical twins and close lookalikes.
STRICT_COSINE_THRESHOLD = 0.54
TOP2_MARGIN_THRESHOLD = 0.10

# CLAHE (Contrast Limited Adaptive Histogram Equalization) parameters on LAB L-channel
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)

# Adaptive Template Learning (register once, improve automatically across lighting)
ADAPTIVE_LEARNING_ENABLED = True
ADAPTIVE_MAX_TEMPLATES = 5         # 3 base angles + up to 2 adaptive templates per user
ADAPTIVE_MIN_LIVENESS = 0.95       # Minimum MiniFASNet liveness confidence
ADAPTIVE_MAX_COSINE = 0.38         # Strong ArcFace cosine match required
ADAPTIVE_MIN_LIGHTING_DELTA = 12.0 # Minimum mean-luminance shift (0-255) to count as new lighting
ADAPTIVE_COOLDOWN_SEC = 30.0       # Minimum seconds between adaptive saves per user

# ---------------------------------------------------------------------------
# Camera, Smooth Tracking & Server Defaults
# ---------------------------------------------------------------------------
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 5001                # Avoids macOS AirPlay Receiver conflict on port 5000
DEFAULT_CAMERA_INDEX = 1           # macOS built-in webcam default (Continuity Camera often takes 0)
CAMERA_FALLBACK_ORDER = (1, 0, 2)

WARMUP_FRAMES = 10                 # Let webcam auto-exposure/focus settle before matching
FRAME_SKIP = 6                     # Run background AI check every 6 frames (~5 checks/sec at 30 FPS)
INFERENCE_WIDTH = 640
INFERENCE_HEIGHT = 480
TARGET_FPS = 30
JPEG_QUALITY = 84

# Quality gates
MIN_FACE_SIZE_PX = 75
MIN_FACE_SHARPNESS = 30.0          # Laplacian variance floor for live recognition
REGISTRATION_MIN_SHARPNESS = 40.0  # Slightly stricter sharpness floor during enrollment

# Smooth bounding-box tracking (EMA + vertical head padding)
BOX_EMA_ALPHA = 0.35               # Exponential Moving Average smoothing factor (0..1)
BOX_VERTICAL_PADDING_RATIO = 0.15  # +15% top & +15% bottom padding prevents head clipping
BOX_HORIZONTAL_PADDING_RATIO = 0.06
BOX_STALE_TIMEOUT_SEC = 1.2        # Clear boxes smoothly when user leaves view

# Audit logging cooldown (per-person 15-second isolation)
LOG_COOLDOWN_SEC = 15.0

# Face / Motion Proximity Wake-Up (saves ~70% idle CPU)
MOTION_DIFF_THRESHOLD = 20          # Grayscale pixel delta threshold
MOTION_MIN_RATIO = 0.008            # >= 0.8% changed pixels triggers wake-up
IDLE_STANDBY_SEC = 3.0              # Pause heavy AI after 3s of no motion & no face

# ---------------------------------------------------------------------------
# Enrollment Pose Prompts
# ---------------------------------------------------------------------------
CAPTURE_ANGLES: tuple[tuple[str, str], ...] = (
    ("front", "Look straight at the camera"),
    ("left", "Turn your head slightly left (~20-30 deg)"),
    ("right", "Turn your head slightly right (~20-30 deg)"),
)
REQUIRED_ANGLES: tuple[str, ...] = tuple(angle for angle, _ in CAPTURE_ANGLES)

# ---------------------------------------------------------------------------
# Exact Security Status Banners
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

# OpenCV BGR Palette
COLOR_RED = (68, 68, 239)          # Rose/Crimson (#EF4444 in BGR)
COLOR_GREEN = (129, 185, 16)       # Emerald (#10B981 in BGR)
COLOR_AMBER = (11, 158, 245)       # Amber (#F59E0B in BGR)
COLOR_SLATE = (184, 163, 148)      # Muted slate
COLOR_WHITE = (249, 245, 241)
COLOR_DARK = (30, 23, 15)          # Deep slate (#0F172A-ish in BGR)


@dataclass(slots=True)
class AccessConfig:
    """Runtime configuration shared across Flask web server and CLI runners."""

    db_dir: Path = AUTHORIZED_FACES_DIR
    log_file: Path = ACCESS_LOG_PATH
    camera_index: int = DEFAULT_CAMERA_INDEX
    strict_threshold: float = STRICT_COSINE_THRESHOLD
    top2_margin: float = TOP2_MARGIN_THRESHOLD
    frame_skip: int = FRAME_SKIP
    min_sharpness: float = MIN_FACE_SHARPNESS
    cooldown_sec: float = LOG_COOLDOWN_SEC
    adaptive_learning: bool = ADAPTIVE_LEARNING_ENABLED
    adaptive_max_templates: int = ADAPTIVE_MAX_TEMPLATES
    adaptive_min_liveness: float = ADAPTIVE_MIN_LIVENESS
    adaptive_max_cosine: float = ADAPTIVE_MAX_COSINE
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
