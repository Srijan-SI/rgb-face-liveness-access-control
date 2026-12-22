"""
Module Purpose:
    Computer vision front-end implementing RetinaFace detection, generous
    vertical head-framing padding (+15% top/bottom), Laplacian focus scoring,
    smooth 30+ FPS EMA/template bounding-box tracking, low-CPU motion standby
    (`MotionWakeDetector`), webcam acquisition, and edge-clamped HUD overlays.

Invoked By:
    `app/ml/pipeline.py`, `app/ml/recognizer.py`, and
    `app/services/access_service.py` (`HostCameraStreamManager`).

Dependencies & Data Flow:
    Consumes raw BGR `np.ndarray` frames in RAM -> downscales to 640x480 for
    RetinaFace + MiniFASNet inference -> returns `FaceDetection` objects with
    padded display coordinates and aligned uint8 BGR crops for downstream
    CLAHE + ArcFace embedding extraction.

Configurable Parameters:
    `CAMERA_INDEX`, `INFERENCE_WIDTH`, `INFERENCE_HEIGHT`, `TARGET_FPS`,
    `BOX_EMA_ALPHA`, `BOX_VERTICAL_PADDING_RATIO`, `BOX_HORIZONTAL_PADDING_RATIO`,
    `BOX_STALE_TIMEOUT_SEC`, `MOTION_DIFF_THRESHOLD`, `MOTION_MIN_RATIO`,
    `IDLE_STANDBY_SEC`.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
from deepface import DeepFace

from app.config import (
    CAMERA_FALLBACK_ORDER,
    COLOR_DARK,
    COLOR_SLATE,
    COLOR_WHITE,
    DETECTOR_BACKEND,
)

Box = tuple[int, int, int, int]


@dataclass(slots=True)
class FaceDetection:
    """Detected face geometry and aligned uint8 BGR crop held strictly in RAM."""

    box: Box                         # Padded (x, y, w, h) in display frame coordinates
    raw_box: Box                     # Tight RetinaFace (x, y, w, h) in display coordinates
    infer_box: Box                   # Tight RetinaFace (x, y, w, h) in inference frame
    aligned_face_bgr: np.ndarray     # RetinaFace-aligned uint8 BGR crop
    confidence: float = 0.0
    is_real: bool | None = None
    antispoof_score: float | None = None


def compute_sharpness(bgr_image: np.ndarray) -> float:
    """Compute Laplacian variance on grayscale crop to reject motion-blurred frames."""
    if bgr_image is None or bgr_image.size == 0:
        return 0.0
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def pad_face_box(
    box: Box,
    frame_w: int,
    frame_h: int,
    vertical_pad_ratio: float = 0.15,
    horizontal_pad_ratio: float = 0.06,
) -> Box:
    """
    Expand tight RetinaFace coordinates by +15% vertically (top and bottom)
    so the subject's full head and chin remain framed cleanly without clipping.
    """
    x, y, w, h = box
    pad_y = int(round(h * vertical_pad_ratio))
    pad_x = int(round(w * horizontal_pad_ratio))

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(frame_w, x + w + pad_x)
    y2 = min(frame_h, y + h + pad_y)
    return (x1, y1, max(1, x2 - x1), max(1, y2 - y1))


def _ensure_uint8_bgr(face_img: np.ndarray) -> np.ndarray:
    """Guarantee DeepFace crop outputs are contiguous uint8 BGR arrays for CLAHE."""
    if face_img.dtype != np.uint8:
        max_val = float(np.max(face_img)) if face_img.size > 0 else 1.0
        scaled = face_img * 255.0 if max_val <= 1.0 else face_img
        face_img = np.clip(scaled, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(face_img)


def detect_faces(
    frame: np.ndarray,
    anti_spoofing: bool = True,
    inference_size: tuple[int, int] = (640, 480),
    vertical_pad_ratio: float = 0.15,
    horizontal_pad_ratio: float = 0.06,
) -> tuple[np.ndarray, list[FaceDetection]]:
    """
    Execute RetinaFace localization (and MiniFASNet passive liveness when
    `anti_spoofing=True`) on a 640x480 resized frame for bounded latency.
    """
    orig_h, orig_w = frame.shape[:2]
    target_w, target_h = inference_size

    if orig_w != target_w or orig_h != target_h:
        infer_frame = cv2.resize(
            frame, (target_w, target_h), interpolation=cv2.INTER_AREA
        )
        scale_x = orig_w / float(target_w)
        scale_y = orig_h / float(target_h)
    else:
        infer_frame = frame
        scale_x = 1.0
        scale_y = 1.0

    try:
        raw_faces = DeepFace.extract_faces(
            img_path=infer_frame,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=True,
            align=True,
            color_face="bgr",
            normalize_face=False,
            anti_spoofing=anti_spoofing,
        )
    except ValueError:
        return infer_frame, []

    detections: list[FaceDetection] = []
    for face_obj in raw_faces:
        area = face_obj.get("facial_area", {})
        ix = max(0, int(area.get("x", 0)))
        iy = max(0, int(area.get("y", 0)))
        iw = max(1, int(area.get("w", 1)))
        ih = max(1, int(area.get("h", 1)))

        raw_box: Box = (
            int(round(ix * scale_x)),
            int(round(iy * scale_y)),
            int(round(iw * scale_x)),
            int(round(ih * scale_y)),
        )
        padded_box = pad_face_box(
            raw_box,
            orig_w,
            orig_h,
            vertical_pad_ratio=vertical_pad_ratio,
            horizontal_pad_ratio=horizontal_pad_ratio,
        )

        aligned_crop = face_obj.get("face")
        if aligned_crop is None or getattr(aligned_crop, "size", 0) == 0:
            aligned_crop = infer_frame[iy : iy + ih, ix : ix + iw]
        aligned_bgr = _ensure_uint8_bgr(aligned_crop)

        is_real = face_obj.get("is_real") if anti_spoofing else None
        score_raw = face_obj.get("antispoof_score") if anti_spoofing else None
        score = float(score_raw) if score_raw is not None else None

        detections.append(
            FaceDetection(
                box=padded_box,
                raw_box=raw_box,
                infer_box=(ix, iy, iw, ih),
                aligned_face_bgr=aligned_bgr,
                confidence=float(face_obj.get("confidence", 0.0) or 0.0),
                is_real=is_real,
                antispoof_score=score,
            )
        )

    return infer_frame, detections


class SmoothBoxTracker:
    """
    Inter-keyframe face bounding-box tracker combining quarter-resolution
    normalized cross-correlation (`TM_CCOEFF_NORMED`) with Exponential Moving
    Average (EMA) smoothing so overlays glide smoothly at 30+ FPS without lag
    or stale sticking after the subject departs.
    """

    _TRACK_SCALE = 0.25

    def __init__(
        self,
        ema_alpha: float = 0.35,
        stale_timeout_sec: float = 1.2,
    ) -> None:
        self._alpha = float(np.clip(ema_alpha, 0.05, 1.0))
        self._stale_timeout = stale_timeout_sec
        self._lock = threading.Lock()
        self._smoothed_boxes: list[tuple[float, float, float, float]] = []
        self._template_small: np.ndarray | None = None
        self._last_ai_update: float = 0.0

    def _to_small_gray(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Downscale frame to 25% grayscale so per-frame template matching stays <0.5ms."""
        h, w = frame_bgr.shape[:2]
        sw = max(32, int(round(w * self._TRACK_SCALE)))
        sh = max(24, int(round(h * self._TRACK_SCALE)))
        small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def _extract_template(
        self, small_gray: np.ndarray, box: Box
    ) -> np.ndarray | None:
        sh, sw = small_gray.shape[:2]
        sx = max(0, int(round(box[0] * self._TRACK_SCALE)))
        sy = max(0, int(round(box[1] * self._TRACK_SCALE)))
        bw = max(8, int(round(box[2] * self._TRACK_SCALE)))
        bh = max(8, int(round(box[3] * self._TRACK_SCALE)))
        x2 = min(sw, sx + bw)
        y2 = min(sh, sy + bh)
        if x2 - sx < 8 or y2 - sy < 8:
            return None
        return small_gray[sy:y2, sx:x2].copy()

    def update_from_ai(
        self, frame_bgr: np.ndarray, boxes: list[Box], now: float | None = None
    ) -> None:
        """Blend authoritative RetinaFace keyframe boxes via EMA and refresh template."""
        ts = time.monotonic() if now is None else now
        small_gray = self._to_small_gray(frame_bgr) if len(boxes) == 1 else None

        with self._lock:
            self._last_ai_update = ts
            if not boxes:
                self._smoothed_boxes = []
                self._template_small = None
                return

            if len(boxes) == len(self._smoothed_boxes):
                blended: list[tuple[float, float, float, float]] = []
                a = self._alpha
                for prev, target in zip(self._smoothed_boxes, boxes):
                    blended.append(
                        (
                            a * target[0] + (1.0 - a) * prev[0],
                            a * target[1] + (1.0 - a) * prev[1],
                            a * target[2] + (1.0 - a) * prev[2],
                            a * target[3] + (1.0 - a) * prev[3],
                        )
                    )
                self._smoothed_boxes = blended
            else:
                self._smoothed_boxes = [
                    (float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in boxes
                ]

            if small_gray is not None and len(boxes) == 1:
                self._template_small = self._extract_template(small_gray, boxes[0])
            else:
                self._template_small = None

    def track_frame(
        self, frame_bgr: np.ndarray, now: float | None = None
    ) -> list[Box]:
        """Update smoothed bounding-box coordinates on every intermediate display frame."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            if not self._smoothed_boxes:
                return []
            if ts - self._last_ai_update > self._stale_timeout:
                self._smoothed_boxes = []
                self._template_small = None
                return []

            if len(self._smoothed_boxes) == 1 and self._template_small is not None:
                fh, fw = frame_bgr.shape[:2]
                small_gray = self._to_small_gray(frame_bgr)
                sh, sw = small_gray.shape[:2]
                tpl = self._template_small
                th, tw = tpl.shape[:2]

                bx, by, bw, bh = self._smoothed_boxes[0]
                cx_s = int(round(bx * self._TRACK_SCALE))
                cy_s = int(round(by * self._TRACK_SCALE))
                margin_s = max(10, int(round(max(tw, th) * 0.45)))

                rx1 = max(0, cx_s - margin_s)
                ry1 = max(0, cy_s - margin_s)
                rx2 = min(sw, cx_s + tw + margin_s)
                ry2 = min(sh, cy_s + th + margin_s)

                roi = small_gray[ry1:ry2, rx1:rx2]
                if roi.shape[0] > th and roi.shape[1] > tw:
                    res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, max_loc = cv2.minMaxLoc(res)
                    if max_val >= 0.58:
                        target_x = (rx1 + max_loc[0]) / self._TRACK_SCALE
                        target_y = (ry1 + max_loc[1]) / self._TRACK_SCALE
                        target_x = float(np.clip(target_x, 0, max(0, fw - bw)))
                        target_y = float(np.clip(target_y, 0, max(0, fh - bh)))
                        a = self._alpha
                        self._smoothed_boxes[0] = (
                            a * target_x + (1.0 - a) * bx,
                            a * target_y + (1.0 - a) * by,
                            bw,
                            bh,
                        )

            return [
                (int(round(b[0])), int(round(b[1])), int(round(b[2])), int(round(b[3])))
                for b in self._smoothed_boxes
            ]


class MotionWakeDetector:
    """
    Lightweight frame-difference proximity gate (`cv2.absdiff` on blurred
    160x120 grayscale frames) that suspends heavy neural inference after
    `idle_standby_sec` seconds of stillness with no active face (~70% idle CPU reduction).
    """

    def __init__(
        self,
        diff_threshold: int = 20,
        min_motion_ratio: float = 0.008,
        idle_standby_sec: float = 3.0,
    ) -> None:
        self._diff_threshold = diff_threshold
        self._min_motion_ratio = min_motion_ratio
        self._idle_standby_sec = idle_standby_sec
        self._prev_gray: np.ndarray | None = None
        self._last_activity_ts: float | None = None
        self._in_standby = False

    @property
    def in_standby(self) -> bool:
        """Return True when inference is currently suspended in low-CPU standby."""
        return self._in_standby

    def reset(self, now: float | None = None) -> None:
        """Reset motion history when camera hardware initializes or restarts."""
        self._prev_gray = None
        self._last_activity_ts = time.monotonic() if now is None else now
        self._in_standby = False

    def observe(
        self,
        frame_bgr: np.ndarray,
        has_active_face: bool = False,
        now: float | None = None,
    ) -> tuple[bool, bool, float]:
        """Evaluate motion delta and return `(should_run_ai, just_woke_up, motion_ratio)`."""
        ts = time.monotonic() if now is None else now
        if self._last_activity_ts is None:
            self._last_activity_ts = ts

        small = cv2.resize(frame_bgr, (160, 120), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (7, 7), 0)

        if self._prev_gray is not None:
            diff = cv2.absdiff(self._prev_gray, gray)
            changed = int(np.count_nonzero(diff > self._diff_threshold))
            motion_ratio = changed / float(gray.size)
        else:
            motion_ratio = 1.0

        self._prev_gray = gray

        if has_active_face or motion_ratio >= self._min_motion_ratio:
            self._last_activity_ts = ts
            just_woke = self._in_standby
            self._in_standby = False
            return True, just_woke, motion_ratio

        if ts - self._last_activity_ts >= self._idle_standby_sec:
            self._in_standby = True
            return False, False, motion_ratio

        return True, False, motion_ratio


def open_webcam(
    preferred_index: int = 1, target_fps: int = 30
) -> tuple[cv2.VideoCapture | None, int | None]:
    """Probe preferred webcam index first, falling back across `[1, 0, 2]`."""
    candidates = [preferred_index] + [
        idx for idx in CAMERA_FALLBACK_ORDER if idx != preferred_index
    ]
    for idx in candidates:
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FPS, target_fps)
            ret, test_frame = cap.read()
            if ret and test_frame is not None:
                return cap, idx
        cap.release()
    return None, None


def draw_corner_box(
    frame: np.ndarray,
    box: Box,
    color_bgr: tuple[int, int, int],
    thickness: int = 3,
) -> None:
    """Render a precision biometric reticle (thin outline + corner brackets)."""
    x, y, w, h = box
    x2, y2 = x + w, y + h
    corner = max(14, min(32, int(min(w, h) * 0.2)))

    cv2.rectangle(frame, (x, y), (x2, y2), color_bgr, 1, cv2.LINE_AA)
    cv2.line(frame, (x, y), (x + corner, y), color_bgr, thickness, cv2.LINE_AA)
    cv2.line(frame, (x, y), (x, y + corner), color_bgr, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y), (x2 - corner, y), color_bgr, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y), (x2, y + corner), color_bgr, thickness, cv2.LINE_AA)
    cv2.line(frame, (x, y2), (x + corner, y2), color_bgr, thickness, cv2.LINE_AA)
    cv2.line(frame, (x, y2), (x, y2 - corner), color_bgr, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2 - corner, y2), color_bgr, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2, y2 - corner), color_bgr, thickness, cv2.LINE_AA)


def _fit_font_scale(
    text: str,
    max_width: int,
    base_scale: float,
    min_scale: float = 0.36,
    thickness: int = 2,
) -> float:
    """Dynamically shrink font scale so overlay labels never overflow frame edges."""
    scale = base_scale
    while scale > min_scale:
        (tw, _), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
        )
        if tw <= max_width:
            return scale
        scale -= 0.04
    return min_scale


def draw_box_badge(
    frame: np.ndarray,
    box: Box,
    label: str,
    color_bgr: tuple[int, int, int],
    safe_top: int = 62,
    safe_bottom_margin: int = 50,
) -> Box:
    """
    Draw a status/cosine score badge anchored to `box` and clamped strictly
    within `[12, frame_w - 12]` horizontally and `[safe_top, frame_h - 50]`
    vertically so no characters ever clip at any frame boundary.
    """
    fh, fw = frame.shape[:2]
    margin = 12
    max_text_w = max(80, fw - 2 * margin - 18)
    scale = _fit_font_scale(label, max_text_w, base_scale=0.52, min_scale=0.36, thickness=1)
    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)

    pad_x, pad_y = 9, 6
    badge_w = tw + 2 * pad_x
    badge_h = th + baseline + 2 * pad_y

    bx, by, _, bh = box
    badge_x = max(margin, min(bx, fw - badge_w - margin))

    preferred_y = by - badge_h - 6
    max_y = max(safe_top, fh - safe_bottom_margin - badge_h)
    if preferred_y >= safe_top:
        badge_y = preferred_y
    elif by + bh + 6 + badge_h <= fh - safe_bottom_margin:
        badge_y = by + bh + 6
    else:
        badge_y = max(safe_top, min(by + 6, max_y))

    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (badge_x, badge_y),
        (badge_x + badge_w, badge_y + badge_h),
        COLOR_DARK,
        -1,
    )
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.rectangle(
        frame,
        (badge_x, badge_y),
        (badge_x + badge_w, badge_y + badge_h),
        color_bgr,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        label,
        (badge_x + pad_x, badge_y + pad_y + th),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        COLOR_WHITE,
        1,
        cv2.LINE_AA,
    )
    return (badge_x, badge_y, badge_w, badge_h)


def draw_hud_overlay(
    frame: np.ndarray,
    boxes: list[Box],
    status_text: str,
    color_bgr: tuple[int, int, int],
    detail: str = "",
    fps: float | None = None,
    box_label: str = "",
) -> None:
    """Render tracked biometric reticles, clamped badges, and auto-fitted HUD bars."""
    h, w = frame.shape[:2]
    margin = 16
    max_banner_w = max(120, w - 2 * margin)

    for idx, box in enumerate(boxes):
        draw_corner_box(frame, box, color_bgr, thickness=3)
        if idx == 0 and box_label:
            draw_box_badge(frame, box, box_label, color_bgr)

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 54), COLOR_DARK, -1)
    cv2.rectangle(overlay, (0, h - 44), (w, h), COLOR_DARK, -1)
    cv2.addWeighted(overlay, 0.74, frame, 0.26, 0, frame)
    cv2.line(frame, (0, 54), (w, 54), color_bgr, 2)

    title_scale = _fit_font_scale(
        status_text, max_banner_w, base_scale=0.68, min_scale=0.40, thickness=2
    )
    cv2.putText(
        frame,
        status_text,
        (margin, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        title_scale,
        color_bgr,
        2,
        cv2.LINE_AA,
    )

    if detail:
        detail_scale = _fit_font_scale(
            detail, max_banner_w, base_scale=0.46, min_scale=0.34, thickness=1
        )
        cv2.putText(
            frame,
            detail,
            (margin, h - 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            detail_scale,
            COLOR_WHITE,
            1,
            cv2.LINE_AA,
        )

    if fps is not None:
        cv2.putText(
            frame,
            f"{fps:.1f} FPS",
            (margin, h - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            COLOR_SLATE,
            1,
            cv2.LINE_AA,
        )
