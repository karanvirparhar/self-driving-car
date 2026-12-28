"""Record driving sessions with gamepad control."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import csv
from datetime import datetime
import cv2
from PIL import Image
import signal
import threading
import time

from .camera import Camera
from .controller import GamepadController, create_controller
from config import MAX_THROTTLE_CEILING, load_config


def _handle_shutdown_signal(_signum, _frame):
    raise KeyboardInterrupt


# Default Recorded Data Structure
# data/
# └── session_20261106_113812/          # Auto-generated timestamped folder
#     ├── frames/
#     │   ├── 000000001.jpg
#     │   ├── 000000002.jpg
#     │   ├── 000000003.jpg
#     │   └── ...                       # One JPEG per frame
#     └── labels.csv                    # All labels in one file
# labels.csv Format (3 columns)
# frame,steering,throttle
# 000000001.jpg,0.00,0.08
# 000000002.jpg,0.04,0.08
# 000000003.jpg,-0.08,0.05

def parse_args():
    parser = argparse.ArgumentParser(description="Record camera frames and gamepad driving labels.")
    parser.add_argument("output_dir", nargs="?", help="Output directory (default: timestamped data/session_*)")
    parser.add_argument("--output", dest="output_option", help="Output directory")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Collect labels only; do not enable car motors.",
    )
    parser.add_argument(
        "--max-throttle", type=float, default=None,
        help="Cap throttle for this session below car.max_throttle "
             "(default: car.max_throttle from config.yaml).",
    )
    args = parser.parse_args()
    if args.output_dir and args.output_option:
        parser.error("specify the output directory either positionally or with --output, not both")
    if args.max_throttle is not None and not 0 < args.max_throttle <= MAX_THROTTLE_CEILING:
        parser.error(
            f"--max-throttle must be greater than 0 and no more than {MAX_THROTTLE_CEILING}."
        )
    args.output = args.output_option or args.output_dir
    if args.output is None:
        args.output = f"data/session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    return args


class CarWatchdog:
    """Stops motor output if recording/control updates stall."""

    def __init__(self, car, timeout_s):
        self.car = car
        self.timeout_s = float(timeout_s)
        if self.timeout_s <= 0:
            raise ValueError("safety.command_timeout_s must be greater than zero.")
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.last_command = time.monotonic()
        self.timed_out = False
        self.error = None
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()

    def set_controls(self, steering, throttle):
        with self.lock:
            if self.error:
                raise RuntimeError(f"Motor watchdog failed: {self.error}") from self.error
            self.car.set_controls(steering, throttle)
            self.last_command = time.monotonic()
            self.timed_out = False

    def _watch(self):
        while not self.stop_event.wait(min(0.05, self.timeout_s / 4)):
            with self.lock:
                if self.timed_out or time.monotonic() - self.last_command <= self.timeout_s:
                    continue
                try:
                    self.car.stop()
                    self.timed_out = True
                    print("Control update timed out; car stopped.")
                except Exception as exc:
                    self.error = exc
                    self.stop_event.set()

    def close(self):
        self.stop_event.set()
        self.thread.join()
        with self.lock:
            try:
                self.car.stop()
            finally:
                self.car.close()


class MomentarySteering:
    """Steering follows the stick directly, like an RC toy car.

    The controller's deadzone already filters resting jitter, so the
    stick's own spring provides the self-centering: release the stick and
    the wheels return to straight.
    """

    def __init__(self):
        self.value = 0.0

    def update(self, requested: float, reset: bool = False) -> float:
        self.value = 0.0 if reset else requested
        return self.value


def drive_limits(cfg, max_throttle=None):
    """Combined steering/throttle limits for manual gamepad driving.

    max_throttle optionally caps this session's throttle below the
    configured car.max_throttle; it can never raise it.
    """
    steering_limit = float(cfg.car.max_steering)
    throttle_limit = float(cfg.car.max_throttle)
    if max_throttle is not None:
        throttle_limit = min(max_throttle, throttle_limit)
    return steering_limit, throttle_limit


class DriveControls:
    """Open motor hardware only after the operator requests movement."""

    def __init__(self, car_factory, timeout_s):
        self.car_factory = car_factory
        self.timeout_s = timeout_s
        self.watchdog = None

    def set_controls(self, steering, throttle):
        if self.watchdog is None and (steering != 0.0 or throttle != 0.0):
            self.watchdog = CarWatchdog(self.car_factory(), self.timeout_s)
        if self.watchdog:
            self.watchdog.set_controls(steering, throttle)

    def close(self):
        if self.watchdog:
            self.watchdog.close()


def main():
    args = parse_args()
    signal.signal(signal.SIGTERM, _handle_shutdown_signal)
    cfg = load_config()
    rec_cfg = cfg.recording
    cam_cfg = cfg.camera
    steering_limit, throttle_limit = drive_limits(cfg, args.max_throttle)
    import pygame

    camera = None
    controller = None
    drive_controls = None
    csv_file = None
    writer = None
    pygame_ready = False
    index = 0
    recording = False
    steering_behavior = MomentarySteering()
    out = Path(args.output)
    try:
        if not args.dry_run:
            print(
                "Manual drive-and-record mode enabled. Keep the area clear, use "
                "wheels-raised tests first, and keep power disconnect accessible."
            )
            controller = GamepadController()
        else:
            controller = create_controller()

        camera = Camera(
            width=cam_cfg.width,
            height=cam_cfg.height,
            fps=cam_cfg.fps,
            opencv_index=cam_cfg.opencv_index,
            rotate_180=cam_cfg.rotate_180,
        )
        if not args.dry_run:
            from car.car_adapter import CarAdapter
            watchdog_timeout = float(cfg.safety.command_timeout_s)
            if watchdog_timeout <= 0:
                raise ValueError("safety.command_timeout_s must be greater than zero.")
            drive_controls = DriveControls(CarAdapter, watchdog_timeout)

        pygame.init()
        pygame_ready = True
        screen = pygame.display.set_mode((640, 480))
        pygame.display.set_caption("Self-Driving Car Recorder — Start=record, X=stop")
        clock = pygame.time.Clock()

        print(f"Camera: {camera._backend} | FPS: {cam_cfg.fps}")
        print("Press gamepad Start to begin recording; press X to stop and save.")
        if not args.dry_run:
            print(
                f"Drive limits: max_steering={steering_limit:.2f} "
                f"max_throttle={throttle_limit:.2f}"
            )
            print("Motor and steering hardware activate only when you move a control.")
        else:
            print("Labels only (dry run); motors are disabled.")

        while True:
            state = controller.get_state()
            if state.record_stop:
                if recording:
                    print("X pressed; stopping recording.")
                break

            steering = steering_behavior.update(
                state.steering, reset=state.emergency_stop
            )
            steering = max(-steering_limit, min(steering_limit, steering))
            throttle = max(-throttle_limit, min(throttle_limit, state.throttle))
            if state.emergency_stop:
                throttle = 0.0
            if drive_controls:
                drive_controls.set_controls(steering, throttle)

            frame = camera.read()
            if state.record_start and not recording:
                frames_dir = out / "frames"
                frames_dir.mkdir(parents=True, exist_ok=False)
                csv_file = (out / "labels.csv").open("w", newline="")
                writer = csv.DictWriter(csv_file, fieldnames=["frame", "steering", "throttle"])
                writer.writeheader()
                recording = True
                print(f"Recording started: {out}")
                print(
                    f"Recorded label limits: max_steering={steering_limit:.2f} "
                    f"max_throttle={throttle_limit:.2f}"
                )

            if recording:
                filename = f"{index:09d}.jpg"
                Image.fromarray(frame).save(frames_dir / filename, quality=rec_cfg.jpeg_quality)
                writer.writerow({
                    "frame": filename,
                    "steering": round(steering, 3),
                    "throttle": round(throttle, 3),
                })
                csv_file.flush()
                index += 1

            preview = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), (640, 480))
            cv2.putText(preview, f"steer {steering:+.2f} throttle {throttle:+.2f}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            status = "RECORDING" if recording else "WAITING: press Start"
            cv2.putText(preview, status, (10, 55), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 255) if recording else (255, 255, 0), 2)
            pygame.surfarray.blit_array(screen, cv2.cvtColor(preview, cv2.COLOR_BGR2RGB).swapaxes(0, 1))
            pygame.display.flip()
            clock.tick(cam_cfg.fps)

    except KeyboardInterrupt:
        print("\nRecording interrupted.")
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
                    try:
                        if csv_file:
                            csv_file.close()
                    finally:
                        if pygame_ready:
                            pygame.quit()
        if index:
            print(f"Saved {index} frames to {out}")
        else:
            print("No recording saved.")


if __name__ == "__main__":
    main()