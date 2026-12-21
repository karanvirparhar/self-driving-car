"""Autonomous driving with trained model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import threading
import signal
import time
import numpy as np
import torch
from PIL import Image
from training.model import DrivingCNN
from recording.camera import Camera
from car.mock_adapter import MockCar
from car.car_adapter import CarAdapter
from config import load_config


def _handle_shutdown_signal(_signum, _frame):
    raise KeyboardInterrupt


class ControlWatchdog:
    def __init__(self, car, timeout_s):
        if timeout_s <= 0:
            raise ValueError("--timeout must be greater than zero.")
        self.car = car
        self.timeout_s = timeout_s
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.last_update = time.monotonic()
        self.timed_out = False
        self.error = None
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()

    def set_controls(self, steering, throttle):
        with self.lock:
            if self.error:
                raise RuntimeError(f"Control watchdog failed: {self.error}") from self.error
            if self.timed_out:
                raise RuntimeError("Control watchdog timeout; motors have been stopped.")
            self.car.set_controls(steering, throttle)
            self.last_update = time.monotonic()

    def _watch(self):
        while not self.stop_event.wait(min(0.05, self.timeout_s / 4)):
            with self.lock:
                if self.timed_out or time.monotonic() - self.last_update <= self.timeout_s:
                    continue
                try:
                    self.car.stop()
                    self.timed_out = True
                    print("Control watchdog timeout; motors stopped.")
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


def preprocess_frame(frame, image_size, mean, std):
    """Resize and normalize an RGB frame using checkpoint training settings."""
    height, width = image_size
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    image = Image.fromarray(frame).convert("RGB").resize((width, height), resampling)
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    pixels = (pixels - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    tensor = np.transpose(pixels, (2, 0, 1)).copy()
    return torch.from_numpy(tensor).unsqueeze(0)


def parse_args():
    """Parse: [--model models/lane-following-model.pt] [--index 0] [--dry-run] [--enable-motors]"""
    args = sys.argv[1:]
    
    model_path = "models/lane-following-model.pt"
    index = 0
    dry_run = True
    enable_motors = False
    max_throttle = 0.40
    timeout = 0.35
    
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--model" and i + 1 < len(args):
            model_path = args[i + 1]
            i += 2
        elif arg == "--index" and i + 1 < len(args):
            index = int(args[i + 1])
            i += 2
        elif arg == "--dry-run":
            dry_run = True
            i += 1
        elif arg == "--enable-motors":
            enable_motors = True
            dry_run = False
            i += 1
        elif arg == "--max-throttle" and i + 1 < len(args):
            max_throttle = float(args[i + 1])
            i += 2
        elif arg == "--timeout" and i + 1 < len(args):
            timeout = float(args[i + 1])
            i += 2
        else:
            print(f"Unknown argument: {arg}")
            sys.exit(1)
    
    if not 0 < max_throttle <= 0.4:
        raise ValueError("--max-throttle must be greater than 0 and no more than 0.4.")

    return model_path, index, dry_run, enable_motors, max_throttle, timeout


def main():
    signal.signal(signal.SIGTERM, _handle_shutdown_signal)
    model_path, index, dry_run, enable_motors, max_throttle, timeout = parse_args()

    if timeout <= 0:
        raise ValueError("--timeout must be greater than zero.")
    torch.set_num_threads(1)
    device = torch.device("cpu")
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    model = DrivingCNN().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    
    cfg = load_config()
    cam_cfg = cfg.camera
    steering_limit = min(0.65, float(cfg.car.max_steering))
    throttle_limit = min(max_throttle, float(cfg.car.max_throttle))
    image_size = ckpt.get("image_size", [cfg.model.height, cfg.model.width])
    normalization = ckpt.get(
        "normalization",
        {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
    )
    mean = normalization["mean"]
    std = normalization["std"]

    car = CarAdapter() if enable_motors else MockCar()
    camera = None
    watchdog = None
    try:
        camera = Camera(
            width=cam_cfg.width,
            height=cam_cfg.height,
            fps=cam_cfg.fps,
            opencv_index=index,
            rotate_180=cam_cfg.rotate_180,
        )
        print(
            f"Model loaded; input size: {image_size}. "
            f"Effective limits: max_steering={steering_limit:.2f} "
            f"max_throttle={throttle_limit:.2f} "
            f"(requested max_throttle={max_throttle:.2f}). "
            f"Motor timeout: {timeout:.2f}s."
        )
        while True:
            cycle_started = time.monotonic()
            frame = camera.read()
            x = preprocess_frame(frame, image_size, mean, std)
            with torch.no_grad():
                steering, throttle = model(x).squeeze(0).tolist()
            steering = max(-steering_limit, min(steering_limit, steering))
            throttle = max(0.0, min(throttle_limit, throttle))
            if enable_motors:
                if watchdog is None:
                    watchdog = ControlWatchdog(car, timeout)
                watchdog.set_controls(steering, throttle)
            else:
                car.set_controls(steering, throttle)
            print(
                f"prediction steering={steering:+.3f} throttle={throttle:+.3f} "
                f"cycle={time.monotonic() - cycle_started:.3f}s"
            )
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("Stopping.")
    finally:
        try:
            if watchdog:
                watchdog.close()
            else:
                try:
                    car.stop()
                finally:
                    car.close()
        finally:
            if camera:
                camera.close()


if __name__ == "__main__":
    main()