"""
Optional Terminal CLI Runner for RGB Webcam Office Access Control.

Refactored to share the modular `core/` biometric engine (RetinaFace single-
person check, MiniFASNet RGB anti-spoofing, CLAHE lighting normalization +
ArcFace twin-safe matching, adaptive template learning, EMA smooth box
tracking, and 5-second cooldown CSV logging).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from core.config import (
    ACCESS_LOG_PATH,
    ADAPTIVE_LEARNING_ENABLED,
    AUTHORIZED_FACES_DIR,
    COLOR_SLATE,
    DEFAULT_CAMERA_INDEX,
    FRAME_SKIP,
    IDLE_STANDBY_SEC,
    LOG_COOLDOWN_SEC,
    MIN_FACE_SHARPNESS,
    MSG_STANDBY,
    STRICT_COSINE_THRESHOLD,
    TARGET_FPS,
    TOP2_MARGIN_THRESHOLD,
    WARMUP_FRAMES,
    AccessConfig,
)
from core.detector import (
    MotionWakeDetector,
    SmoothBoxTracker,
    draw_hud_overlay,
    open_webcam,
)
from core.recognizer import (
    AccessDecision,
    AsyncInferenceWorker,
    BiometricAccessEngine,
    has_registered_faces,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Terminal CLI for Real-Time RGB Webcam Office Access Control."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=DEFAULT_CAMERA_INDEX,
        help=(
            f"Preferred webcam device index (default: {DEFAULT_CAMERA_INDEX} on macOS; "
            "auto-falls back across [1, 0, 2])."
        ),
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=AUTHORIZED_FACES_DIR,
        help="Directory with registered face folders (default: authorized_faces).",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=ACCESS_LOG_PATH,
        help="CSV file path for access logs (default: access_log.csv).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=STRICT_COSINE_THRESHOLD,
        help=f"Strict ArcFace CLAHE cosine threshold (default: {STRICT_COSINE_THRESHOLD}).",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=TOP2_MARGIN_THRESHOLD,
        help=f"Minimum gap between top-2 distinct identities (default: {TOP2_MARGIN_THRESHOLD}).",
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=FRAME_SKIP,
        help=f"Run background DeepFace check every N frames (default: {FRAME_SKIP}).",
    )
    parser.add_argument(
        "--min-sharpness",
        type=float,
        default=MIN_FACE_SHARPNESS,
        help=f"Minimum face-crop Laplacian variance (default: {MIN_FACE_SHARPNESS}).",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=LOG_COOLDOWN_SEC,
        help=f"Seconds before logging the same user/event again (default: {LOG_COOLDOWN_SEC}).",
    )
    parser.add_argument(
        "--no-adaptive",
        action="store_true",
        help="Disable Adaptive Template Learning.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = AccessConfig(
        db_dir=args.db_dir,
        log_file=args.log_file,
        camera_index=args.camera,
        strict_threshold=args.threshold,
        top2_margin=args.margin,
        frame_skip=args.frame_skip,
        min_sharpness=args.min_sharpness,
        cooldown_sec=args.cooldown,
        adaptive_learning=not args.no_adaptive and ADAPTIVE_LEARNING_ENABLED,
    )

    if not has_registered_faces(cfg.db_dir):
        print(
            f"Error: No registered faces found in '{cfg.db_dir}/'.\n"
            "Run `python register.py` (or launch the web dashboard with `python app.py`) first."
        )
        return 1

    engine = BiometricAccessEngine(cfg)
    engine.preload_models()

    cap, active_camera = open_webcam(cfg.camera_index)
    if cap is None:
        print(f"Error: Could not open any webcam (tried preferred index {cfg.camera_index}).")
        return 1
    print(f"Webcam active on camera index {active_camera}. Press [Q] in the window to quit.\n")

    box_tracker = SmoothBoxTracker()
    motion_detector = MotionWakeDetector(idle_standby_sec=IDLE_STANDBY_SEC)
    worker = AsyncInferenceWorker(engine=engine, box_tracker=box_tracker)
    worker.start()

    frame_count = 0
    fps = float(TARGET_FPS)
    fps_counter = 0
    fps_timer = time.monotonic()

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Error: Failed to read frame from webcam.")
                return 1

            frame_count += 1
            fps_counter += 1
            now = time.monotonic()
            decision = worker.latest_decision

            if frame_count > WARMUP_FRAMES:
                should_run_ai, just_woke, _ = motion_detector.observe(
                    frame, has_active_face=bool(decision.boxes), now=now
                )
                if not should_run_ai:
                    if not decision.standby:
                        box_tracker.update_from_ai(frame, [], now=now)
                        worker.set_decision(
                            AccessDecision(
                                status_text=MSG_STANDBY,
                                state="idle",
                                color_bgr=COLOR_SLATE,
                                liveness_verdict="STANDBY",
                                detail="Low-CPU proximity standby — step into view to wake",
                                standby=True,
                            )
                        )
                        decision = worker.latest_decision
                else:
                    active_frame = frame_count - WARMUP_FRAMES
                    if (
                        just_woke
                        or active_frame == 1
                        or (active_frame % max(1, cfg.frame_skip) == 0)
                    ):
                        worker.submit(frame)

            elapsed = now - fps_timer
            if elapsed >= 0.5:
                fps = fps_counter / elapsed
                fps_counter = 0
                fps_timer = now

            smooth_boxes = box_tracker.track_frame(frame, now=now)
            box_label = (
                f"{decision.matched_name} | cos {decision.distance_score:.2f}"
                if decision.granted and decision.matched_name and decision.distance_score is not None
                else ""
            )
            draw_hud_overlay(
                frame,
                boxes=smooth_boxes,
                status_text=decision.status_text,
                color_bgr=decision.color_bgr,
                detail=decision.detail,
                fps=fps,
                show_quit_hint=True,
                box_label=box_label,
            )
            cv2.imshow("RGB Webcam Office Access Control", frame)

            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        worker.stop()
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
