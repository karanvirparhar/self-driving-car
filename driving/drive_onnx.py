"""Run the driving model with ONNX Runtime."""
import argparse
import json
import math
from pathlib import Path
import sys
import threading
import time

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

from car.car_adapter import CarAdapter
from car.mock_adapter import MockCar
from config import load_config
from recording.camera import Camera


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


def parse_args():
    parser = argparse.ArgumentParser(description="Drive using an ONNX model and ONNX Runtime.")
    parser.add_argument("--model", default="models/lane-following-model.onnx")
    parser.add_argument("--index", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--dry-run", action="store_true", help="Print controls without moving hardware (default)")
    parser.add_argument("--enable-motors", action="store_true", help="Enable PiRacer motors")
    parser.add_argument("--max-throttle", type=float, default=0.05)
    parser.add_argument("--timeout", type=float, default=0.35)
    args = parser.parse_args()
    if not 0 < args.max_throttle <= 0.4:
        parser.error("--max-throttle must be greater than 0 and no more than 0.4.")
    if args.timeout <= 0:
        parser.error("--timeout must be greater than zero.")
    return args


def preprocess_frame(frame, image_size, mean, std):
    height, width = image_size
    image = Image.fromarray(frame).convert("RGB")
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    image = image.resize((width, height), resampling)
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    pixels = (pixels - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.transpose(pixels, (2, 0, 1))[None, ...].astype(np.float32, copy=False)


def main():
    args = parse_args()
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise SystemExit(
            "ONNX Runtime is not installed. Install it with "
            "`python -m pip install -r requirements-pi-onnx.txt`."
        ) from exc

    model_path = Path(args.model)
    if not model_path.is_file():
        raise SystemExit(f"ONNX model not found: {model_path}")
    metadata_path = model_path.with_suffix(".json")
    if not metadata_path.is_file():
        raise SystemExit(f"ONNX metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text())
    image_size = metadata["image_size"]
    if (
        not isinstance(image_size, list)
        or len(image_size) != 2
        or any(not isinstance(size, int) or size <= 0 for size in image_size)
    ):
        raise ValueError("ONNX metadata image_size must be [height, width] with positive integers.")
    if metadata.get("outputs") != ["steering", "throttle"]:
        raise ValueError("ONNX metadata outputs must be ordered as ['steering', 'throttle'].")

    cfg = load_config()
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise RuntimeError("ONNX model must have one image input and one controls output.")
    input_name = inputs[0].name
    normalization = metadata.get("normalization", {})
    mean = normalization.get("mean", [0.5, 0.5, 0.5])
    std = normalization.get("std", [0.5, 0.5, 0.5])
    if (
        len(mean) != 3
        or len(std) != 3
        or not all(math.isfinite(float(value)) for value in mean + std)
        or any(float(value) <= 0 for value in std)
    ):
        raise ValueError("ONNX metadata normalization must contain three means and positive standard deviations.")

    if args.enable_motors:
        answer = input(
            "Confirm wheels are lifted, controls are verified, and power can be "
            "disconnected; type 'yes' to enable motors: "
        ).strip().lower()
        if answer != "yes":
            raise SystemExit("Motor enable cancelled.")
        car = CarAdapter()
    else:
        car = MockCar()

    camera = None
    watchdog = None
    try:
        cam_cfg = cfg.camera
        camera = Camera(
            width=cam_cfg.width,
            height=cam_cfg.height,
            fps=cam_cfg.fps,
            opencv_index=args.index,
            rotate_180=cam_cfg.rotate_180,
        )
        if args.enable_motors:
            watchdog = ControlWatchdog(car, args.timeout)

        print(f"ONNX model: {model_path} | image: {image_size}")
        while True:
            started = time.monotonic()
            tensor = preprocess_frame(camera.read(), image_size, mean, std)
            controls = session.run([outputs[0].name], {input_name: tensor})[0].reshape(-1)
            if controls.size != 2:
                raise RuntimeError(f"Expected steering and throttle outputs, received {controls.size} values.")
            if not np.all(np.isfinite(controls)):
                raise RuntimeError("ONNX model returned non-finite steering or throttle.")
            steering, throttle = controls.tolist()
            steering = max(-float(cfg.car.max_steering), min(float(cfg.car.max_steering), steering))
            throttle_limit = min(args.max_throttle, float(cfg.car.max_throttle))
            throttle = max(0.0, min(throttle_limit, throttle))
            if watchdog:
                watchdog.set_controls(steering, throttle)
            else:
                car.set_controls(steering, throttle)
            print(
                f"prediction steering={steering:+.3f} throttle={throttle:+.3f} "
                f"inference={time.monotonic() - started:.3f}s"
            )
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
