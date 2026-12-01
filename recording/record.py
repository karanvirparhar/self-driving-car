"""Record driving sessions with gamepad control."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import csv
from datetime import datetime
import cv2
from PIL import Image
import threading
import time

from .camera import Camera
from .controller import GamepadController, create_controller
from config import load_config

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
        "--drive", action="store_true",
        help="Enable PiRacer motors and drive while recording (requires gamepad and typed confirmation)",
    )
    args = parser.parse_args()
    if args.output_dir and args.output_option:
        parser.error("specify the output directory either positionally or with --output, not both")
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


def main():
    args = parse_args()
    cfg = load_config()
    rec_cfg = cfg.recording
    cam_cfg = cfg.camera
    safety_cfg = cfg.safety
    import pygame

    camera = None
    controller = None
    watchdog = None
    csv_file = None
    pygame_ready = False
    index = 0
    out = Path(args.output)
    try:
        if args.drive:
            print("Manual drive-and-record mode will move the car. Test with wheels raised first.")
            if input("Confirm the driving area is clear and power can be disconnected; type 'yes': ").strip().lower() != "yes":
                print("Aborted.")
                return
            controller = GamepadController()
        else:
            controller = create_controller()

        camera = Camera(
            width=cam_cfg.width,
            height=cam_cfg.height,
            fps=cam_cfg.fps,
            opencv_index=cam_cfg.opencv_index,
        )
        if args.drive:
            from car.car_adapter import CarAdapter
            watchdog_timeout = float(cfg.safety.command_timeout_s)
            if watchdog_timeout <= 0:
                raise ValueError("safety.command_timeout_s must be greater than zero.")
            watchdog = CarWatchdog(CarAdapter(), watchdog_timeout)

        frames_dir = out / "frames"
        frames_dir.mkdir(parents=True, exist_ok=False)
        csv_file = (out / "labels.csv").open("w", newline="")
        writer = csv.DictWriter(csv_file, fieldnames=["frame", "steering", "throttle"])
        writer.writeheader()

        pygame.init()
        pygame_ready = True
        screen = pygame.display.set_mode((640, 480))
        pygame.display.set_caption("Self-Driving Car Recorder — Gamepad (A=stop, Start=quit)")
        clock = pygame.time.Clock()

        print(f"Recording to {out} | Camera: {camera._backend} | FPS: {cam_cfg.fps}")
        if args.drive:
            print("Live motor control enabled. Start button quits and stops the car.")
        else:
            print("Recording labels only; use --drive to control the PiRacer while recording.")

        while True:
            state = controller.get_state()
            if state.quit:
                break

            steering_limit = min(float(safety_cfg.max_steering), float(cfg.car.max_steering))
            throttle_limit = min(float(rec_cfg.max_throttle), float(cfg.car.max_throttle))
            steering = max(-steering_limit, min(steering_limit, state.steering))
            throttle = max(-throttle_limit, min(throttle_limit, state.throttle))
            if state.emergency_stop:
                throttle = 0.0
            if watchdog:
                watchdog.set_controls(steering, throttle)

            frame = camera.read()
            filename = f"{index:09d}.jpg"
            Image.fromarray(frame).save(frames_dir / filename, quality=rec_cfg.jpeg_quality)
            writer.writerow({
                "frame": filename,
                "steering": round(steering, 3),
                "throttle": round(throttle, 3),
            })
            csv_file.flush()

            preview = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), (640, 480))
            cv2.putText(preview, f"steer {steering:+.2f} throttle {throttle:+.2f}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            pygame.surfarray.blit_array(screen, cv2.cvtColor(preview, cv2.COLOR_BGR2RGB).swapaxes(0, 1))
            pygame.display.flip()
            index += 1
            clock.tick(cam_cfg.fps)

    except KeyboardInterrupt:
        print("\nRecording interrupted.")
    finally:
        try:
            if watchdog:
                watchdog.close()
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


if __name__ == "__main__":
    main()