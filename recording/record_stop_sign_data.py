"""Capture gamepad-labeled stop-sign classification images."""
import argparse
from datetime import datetime
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import pygame
from PIL import Image

from car.car_adapter import CarAdapter
from config import MAX_THROTTLE_CEILING, load_config
from .camera import Camera
from .controller import GamepadController
from .record import DriveControls, MomentarySteering, drive_limits


STOP_CLASS = "stop"
NO_STOP_CLASS = "no-stop"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Capture stop-sign and no-stop images using two gamepad buttons."
    )
    parser.add_argument(
        "--output",
        default="data/stop-sign-data",
        help="Dataset root directory (default: data/stop-sign-data)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Capture images only; do not enable car motors.",
    )
    parser.add_argument(
        "--max-throttle", type=float, default=None,
        help="Cap throttle for this session below car.max_throttle "
             "(default: car.max_throttle from config.yaml).",
    )
    args = parser.parse_args()
    if args.max_throttle is not None and not 0 < args.max_throttle <= MAX_THROTTLE_CEILING:
        parser.error(
            f"--max-throttle must be greater than 0 and no more than {MAX_THROTTLE_CEILING}."
        )
    return args


def label_for_button_press(
    stop_pressed, no_stop_pressed, was_stop_pressed, was_no_stop_pressed
):
    """Return one class per button press, ignoring holds and simultaneous presses."""
    if stop_pressed and no_stop_pressed:
        return None
    if stop_pressed and not was_stop_pressed:
        return STOP_CLASS
    if no_stop_pressed and not was_no_stop_pressed:
        return NO_STOP_CLASS
    return None


def next_image_path(class_dir):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    image_path = class_dir / f"{timestamp}.jpg"
    suffix = 1
    while image_path.exists():
        image_path = class_dir / f"{timestamp}_{suffix}.jpg"
        suffix += 1
    return image_path


def main():
    args = parse_args()
    cfg = load_config()
    camera_cfg = cfg.camera
    recording_cfg = cfg.recording
    steering_limit, throttle_limit = drive_limits(cfg, args.max_throttle)
    output_dir = Path(args.output)
    class_dirs = {
        STOP_CLASS: output_dir / STOP_CLASS,
        NO_STOP_CLASS: output_dir / NO_STOP_CLASS,
    }
    for class_dir in class_dirs.values():
        class_dir.mkdir(parents=True, exist_ok=True)

    camera = None
    controller = None
    drive_controls = None
    pygame_ready = False
    counts = {STOP_CLASS: 0, NO_STOP_CLASS: 0}
    was_stop_pressed = False
    was_no_stop_pressed = False
    steering_behavior = MomentarySteering()
    try:
        controller = GamepadController()
        available_buttons = controller.joystick.get_numbuttons()
        if max(controller.stop_sign_button, controller.no_stop_sign_button) >= available_buttons:
            raise RuntimeError(
                "Configured stop-sign capture button is unavailable. "
                f"Gamepad has {available_buttons} button(s); update "
                "gamepad.stop_sign_button and gamepad.no_stop_sign_button in config.yaml."
            )
        if not args.dry_run:
            drive_controls = DriveControls(
                CarAdapter, float(cfg.safety.command_timeout_s)
            )

        camera = Camera(
            width=camera_cfg.width,
            height=camera_cfg.height,
            fps=camera_cfg.fps,
            opencv_index=camera_cfg.opencv_index,
            rotate_180=camera_cfg.rotate_180,
        )

        pygame.init()
        pygame_ready = True
        screen = pygame.display.set_mode((640, 480))
        pygame.display.set_caption("Stop-sign Dataset Recorder")
        clock = pygame.time.Clock()

        print(f"Saving images under {output_dir}")
        print(
            f"Button {controller.stop_sign_button}: stop | "
            f"button {controller.no_stop_sign_button}: no-stop"
        )
        if not args.dry_run:
            print(
                "Drive mode: position the car with the gamepad, then press a "
                "capture button to save an image of the current view. Steering "
                "follows the stick (release to straighten, like a real car); "
                "emergency stop straightens the wheels and stops. "
                f"Limits: max_steering={steering_limit:.2f} "
                f"max_throttle={throttle_limit:.2f}. Motors activate only when "
                "you move a control; keep wheels lifted for the first test."
            )
        else:
            print(
                "Each press saves one image; release before capturing the next. "
                "Dry run: images only, motors are disabled."
            )

        while True:
            state = controller.get_state()
            frame = camera.read()

            if drive_controls:
                steering = steering_behavior.update(
                    state.steering, reset=state.emergency_stop
                )
                steering = max(-steering_limit, min(steering_limit, steering))
                throttle = max(-throttle_limit, min(throttle_limit, state.throttle))
                if state.emergency_stop:
                    throttle = 0.0
                drive_controls.set_controls(steering, throttle)

            label = label_for_button_press(
                state.record_stop_sign,
                state.record_no_stop_sign,
                was_stop_pressed,
                was_no_stop_pressed,
            )
            was_stop_pressed = state.record_stop_sign
            was_no_stop_pressed = state.record_no_stop_sign

            if label:
                image_path = next_image_path(class_dirs[label])
                Image.fromarray(frame).save(
                    image_path, quality=recording_cfg.jpeg_quality
                )
                counts[label] += 1
                print(f"Saved {label}: {image_path}")

            if state.quit:
                break

            preview = cv2.resize(
                cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), (640, 480)
            )
            status = (
                f"STOP button {controller.stop_sign_button}: {counts[STOP_CLASS]}  "
                f"NO-STOP button {controller.no_stop_sign_button}: "
                f"{counts[NO_STOP_CLASS]}"
            )
            if state.record_stop_sign and state.record_no_stop_sign:
                status = "Release both capture buttons; no image saved."
            if drive_controls:
                cv2.putText(
                    preview,
                    f"steer {steering:+.2f} throttle {throttle:+.2f}",
                    (10, 84),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                )
            cv2.putText(
                preview,
                status,
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                preview,
                "Quit with configured gamepad quit button",
                (10, 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                2,
            )
            pygame.surfarray.blit_array(
                screen,
                cv2.cvtColor(preview, cv2.COLOR_BGR2RGB).swapaxes(0, 1),
            )
            pygame.display.flip()
            clock.tick(camera_cfg.fps)
    except KeyboardInterrupt:
        print("\nImage capture interrupted.")
    finally:
        try:
            if drive_controls:
                drive_controls.close()
        finally:
            try:
                if camera:
                    camera.close()
            finally:
                try:
                    if controller:
                        controller.close()
                finally:
                    if pygame_ready:
                        pygame.quit()

    print(
        f"Captured {counts[STOP_CLASS]} stop and "
        f"{counts[NO_STOP_CLASS]} no-stop images."
    )


if __name__ == "__main__":
    main()
