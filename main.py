"""
Optional Terminal CLI Runner (`main.py`) using the modular `app.ml` pipeline.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

from app.config import COLOR_SLATE, MSG_STANDBY, Settings
from app.ml.detector import (
    MotionWakeDetector,
    SmoothBoxTracker,
    draw_hud_overlay,
    open_webcam,
)
from app.ml.pipeline import AccessDecision, AsyncInferenceWorker, BiometricPipeline
from app.ml.recognizer import has_registered_faces


def _append_csv(log_path: Path, name: str, distance_score: float) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    exists = log_path.exists() and log_path.stat().st_size > 0
    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(["timestamp", "name", "distance_score", "status"])
        writer.writerow(
            [
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                name,
                f"{distance_score:.4f}",
                "ACCESS GRANTED",
            ]
        )


def parse_args() -> argparse.Namespace:
    defaults = Settings.from_env()
    parser = argparse.ArgumentParser(
        description="Terminal CLI for Real-Time RGB Webcam Office Access Control."
    )
    parser.add_argument("--camera", type=int, default=defaults.camera_index)
    parser.add_argument("--db-dir", type=Path, default=defaults.db_dir)
    parser.add_argument("--log-file", type=Path, default=defaults.log_file)
    parser.add_argument("--threshold", type=float, default=defaults.strict_threshold)
    parser.add_argument("--margin", type=float, default=defaults.top2_margin)
    parser.add_argument("--frame-skip", type=int, default=defaults.frame_skip)
    parser.add_argument("--min-sharpness", type=float, default=defaults.min_sharpness)
    parser.add_argument("--cooldown", type=float, default=defaults.cooldown_sec)
    parser.add_argument("--no-adaptive", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = Settings.from_env(
        camera_index=args.camera,
        db_dir=args.db_dir,
        log_file=args.log_file,
        strict_threshold=args.threshold,
        top2_margin=args.margin,
        frame_skip=args.frame_skip,
        min_sharpness=args.min_sharpness,
        cooldown_sec=args.cooldown,
        adaptive_learning=not args.no_adaptive,
    )

    if not has_registered_faces(settings.db_dir):
        print(
            f"Error: No registered faces found in '{settings.db_dir}'.\n"
            "Run `python register.py` or launch the web dashboard (`python app.py`) first."
        )
        return 1

    pipeline = BiometricPipeline(
        settings=settings,
        on_grant_logged=lambda name, _folder, dist, _live: _append_csv(
            settings.log_file, name, dist
        ),
    )
    pipeline.preload_models()

    cap, active_cam = open_webcam(settings.camera_index, settings.target_fps)
    if cap is None:
        print(f"Error: Could not open webcam (preferred index {settings.camera_index}).")
        return 1
    print(f"Webcam active on camera index {active_cam}. Press [Q] to quit.\n")

    box_tracker = SmoothBoxTracker(
        ema_alpha=settings.box_ema_alpha,
        stale_timeout_sec=settings.box_stale_timeout_sec,
    )
    motion_detector = MotionWakeDetector(
        diff_threshold=settings.motion_diff_threshold,
        min_motion_ratio=settings.motion_min_ratio,
        idle_standby_sec=settings.idle_standby_sec,
    )
    worker = AsyncInferenceWorker(pipeline=pipeline, box_tracker=box_tracker)
    worker.start()

    frame_count = 0
    fps = float(settings.target_fps)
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

            if frame_count > settings.warmup_frames:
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
                    active_frame = frame_count - settings.warmup_frames
                    if (
                        just_woke
                        or active_frame == 1
                        or (active_frame % max(1, settings.frame_skip) == 0)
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
