"""
Optional Terminal CLI Enrollment Script for RGB Webcam Office Access Control.

Refactored to reuse `core/` (RetinaFace single-person check, MiniFASNet
liveness validation, sharpness verification, and macOS camera default index 1
with [1, 0, 2] fallback). Captures 3 clear angles (`front`, `left`, `right`)
into `authorized_faces/<person_name>/` and clears stale embedding caches.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from core.config import (
    AUTHORIZED_FACES_DIR,
    CAPTURE_ANGLES,
    COLOR_AMBER,
    COLOR_DARK,
    COLOR_GREEN,
    COLOR_RED,
    COLOR_WHITE,
    DEFAULT_CAMERA_INDEX,
)
from core.detector import open_webcam
from core.recognizer import (
    clear_stale_caches,
    sanitize_person_name,
    validate_frame_for_registration,
)


def draw_registration_hud(
    frame,
    person_name: str,
    step_idx: int,
    feedback_text: str,
    feedback_color: tuple[int, int, int],
) -> None:
    """Draw enrollment instructions, alignment box, and validation feedback."""
    h, w = frame.shape[:2]

    cv2.rectangle(frame, (0, 0), (w, 92), COLOR_DARK, -1)
    angle_key, instruction = CAPTURE_ANGLES[step_idx]
    cv2.putText(
        frame,
        f"ENROLLING: {person_name}  |  Step {step_idx + 1}/{len(CAPTURE_ANGLES)} ({angle_key.upper()})",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        COLOR_WHITE,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Pose: {instruction}",
        (16, 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        COLOR_AMBER,
        2,
        cv2.LINE_AA,
    )

    box_w, box_h = int(w * 0.36), int(h * 0.60)
    x1 = (w - box_w) // 2
    y1 = (h - box_h) // 2 + 12
    cv2.rectangle(frame, (x1, y1), (x1 + box_w, y1 + box_h), COLOR_AMBER, 2)

    cv2.rectangle(frame, (0, h - 72), (w, h), COLOR_DARK, -1)
    if feedback_text:
        cv2.putText(
            frame,
            feedback_text,
            (16, h - 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            feedback_color,
            2,
            cv2.LINE_AA,
        )
    cv2.putText(
        frame,
        "[SPACE] Capture   |   [R] Retake Previous   |   [Q] Quit",
        (16, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        COLOR_WHITE,
        1,
        cv2.LINE_AA,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Register 3 face angles (front, left, right) for office access control."
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Authorized person's name (if omitted, prompted interactively).",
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
        help="Directory storing registered faces (default: authorized_faces).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing images for this person without prompting.",
    )
    parser.add_argument(
        "--skip-liveness",
        action="store_true",
        help="Skip MiniFASNet anti-spoofing check during enrollment (not recommended).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    raw_name = args.name or input("Enter authorized person's full name: ")
    person_name = sanitize_person_name(raw_name)
    if not person_name:
        print("Error: Please enter a valid name containing letters or numbers.")
        return 1

    person_dir = args.db_dir / person_name
    if person_dir.exists() and any(person_dir.glob("*.jpg")) and not args.overwrite:
        choice = input(
            f"'{person_dir}' already exists. Overwrite existing photos? [y/N]: "
        ).strip().lower()
        if choice != "y":
            print("Enrollment cancelled.")
            return 0

    person_dir.mkdir(parents=True, exist_ok=True)

    cap, active_cam = open_webcam(args.camera)
    if cap is None:
        print(f"Error: Could not open webcam (tried preferred index {args.camera}).")
        return 1

    print(f"\nStarting 3-angle enrollment for '{person_name}' on camera {active_cam}...")
    print("Controls: [SPACE] Capture | [R] Retake previous angle | [Q] Quit\n")

    step_idx = 0
    saved_paths: list[Path] = []
    feedback_text = "Center your face inside the amber guide and press SPACE."
    feedback_color = COLOR_WHITE

    try:
        while step_idx < len(CAPTURE_ANGLES):
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Error: Failed to read frame from webcam.")
                return 1

            display = cv2.flip(frame, 1)
            draw_registration_hud(
                display, person_name, step_idx, feedback_text, feedback_color
            )
            cv2.imshow("Office Access Control - Enroll Face", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("Enrollment aborted by user.")
                return 0

            if key == ord("r") and step_idx > 0:
                step_idx -= 1
                prev_path = saved_paths.pop()
                prev_path.unlink(missing_ok=True)
                feedback_text = f"Retaking '{CAPTURE_ANGLES[step_idx][0]}' angle."
                feedback_color = COLOR_AMBER
                continue

            if key == ord(" "):
                angle_key, _ = CAPTURE_ANGLES[step_idx]
                print(f"Validating '{angle_key}' capture (RetinaFace + MiniFASNet)...")
                is_valid, msg, _ = validate_frame_for_registration(
                    frame, check_liveness=not args.skip_liveness
                )
                if not is_valid:
                    feedback_text = msg
                    feedback_color = COLOR_RED
                    print(f"  [REJECTED] {msg}")
                    continue

                out_path = person_dir / f"{angle_key}.jpg"
                cv2.imwrite(str(out_path), frame)
                saved_paths.append(out_path)
                print(f"  [SAVED] {out_path}")

                step_idx += 1
                if step_idx < len(CAPTURE_ANGLES):
                    _, next_hint = CAPTURE_ANGLES[step_idx]
                    feedback_text = f"Saved '{angle_key}'! Next: {next_hint}"
                    feedback_color = COLOR_GREEN
    finally:
        cap.release()
        cv2.destroyAllWindows()

    removed_caches = clear_stale_caches(args.db_dir)
    print(f"\nEnrollment complete for '{person_name}'!")
    print(f"Saved {len(saved_paths)} angles in: {person_dir}")
    if removed_caches:
        print(f"Cleared {removed_caches} stale embedding cache file(s).")
    print("Launch the web dashboard with `python app.py` or CLI with `python main.py`.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
