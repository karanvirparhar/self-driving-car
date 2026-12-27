"""Autonomous driving with stop-sign and obstacle awareness.

Perception (lane-following model, stop-sign classifier, forward
rangefinder) feeds a PerceptionSnapshot each cycle. Each gate turns
perception into an optional (reason, throttle_cap) decision, and
limit_throttle applies every gate to the lane model's throttle proposal,
keeping the lowest cap. Steering always comes from the lane model.

New capabilities are added by implementing a gate in driving/gates.py
and registering it in build_gates(); see the module docstring there.
"""
import argparse
import signal
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from PIL import Image

from car.car_adapter import CarAdapter
from car.hcsr04 import Hcsr04DistanceSensor, MockDistanceSensor
from car.mock_adapter import MockCar
from config import MAX_THROTTLE_CEILING, load_config
from driving.gates import (
    ObstacleGate,
    PerceptionSnapshot,
    StopSignGate,
    limit_throttle,
)
from recording.camera import Camera
from training.model import DrivingCNN, StopSignCNN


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


def load_stop_sign_checkpoint(model_path, device):
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    if ckpt.get("outputs") != ["stop_probability"]:
        raise ValueError(
            f"{model_path} is not a stop-sign classifier checkpoint "
            "(expected outputs=['stop_probability'])."
        )
    model = StopSignCNN().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    normalization = ckpt.get("normalization", {"mean": [0.5] * 3, "std": [0.5] * 3})
    image_size = ckpt.get("image_size")
    if not image_size:
        raise ValueError("Stop-sign checkpoint is missing image_size.")
    return model, image_size, normalization["mean"], normalization["std"]


def load_lane_checkpoint(model_path, device):
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    if ckpt.get("outputs") != ["steering", "throttle"]:
        raise ValueError(
            f"{model_path} is not a lane-following checkpoint "
            "(expected outputs=['steering', 'throttle'])."
        )
    model = DrivingCNN().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    normalization = ckpt.get(
        "normalization", {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]}
    )
    image_size = ckpt.get("image_size")
    if not image_size:
        raise ValueError("Lane-following checkpoint is missing image_size.")
    return model, image_size, normalization["mean"], normalization["std"]


def build_distance_sensor(motors_enabled, obstacle_cfg):
    """Create the distance sensor appropriate for the run mode."""
    if not motors_enabled or not obstacle_cfg.enabled:
        return MockDistanceSensor(), False
    try:
        return Hcsr04DistanceSensor(
            trig_pin=int(obstacle_cfg.trig_pin),
            echo_pin=int(obstacle_cfg.echo_pin),
        ), True
    except RuntimeError as exc:
        raise SystemExit(
            f"{exc} Configure obstacle.trig_pin and obstacle.echo_pin in "
            "config.yaml, or run with --dry-run."
        ) from exc


def build_gates(stop_cfg, obstacle_cfg):
    """Build the throttle gates in increasing precedence order.

    Set obstacle.enabled: false in config.local.yaml until the HC-SR04 is
    wired; the obstacle gate is then left out entirely so an unwired
    sensor can never produce phantom stops.
    """
    gates = [
        StopSignGate(
            probability_threshold=stop_cfg.probability_threshold,
            debounce_frames=stop_cfg.debounce_frames,
            hold_seconds=stop_cfg.hold_seconds,
            cooldown_seconds=stop_cfg.cooldown_seconds,
        ),
    ]
    if obstacle_cfg.enabled:
        gates.append(
            ObstacleGate(
                stop_cm=obstacle_cfg.stop_cm,
                slow_cm=obstacle_cfg.slow_cm,
                creep_throttle=obstacle_cfg.creep_throttle,
            )
        )
    return gates


def perceive_frame(frame, lane_model, lane_image_size, lane_mean, lane_std,
                   stop_model, stop_image_size, stop_mean, stop_std):
    """Run both models on one frame; return (steering, throttle, stop_prob)."""
    lane_x = preprocess_frame(frame, lane_image_size, lane_mean, lane_std)
    stop_x = preprocess_frame(frame, stop_image_size, stop_mean, stop_std)
    with torch.no_grad():
        steering, throttle = lane_model(lane_x).squeeze(0).tolist()
        stop_probability = float(torch.sigmoid(stop_model(stop_x).squeeze()).item())
    return steering, throttle, stop_probability


def parse_args():
    parser = argparse.ArgumentParser(
        description="Drive autonomously with lane following, stop-sign stops, and obstacle avoidance."
    )
    parser.add_argument("--lane-model", default="models/lane-following-model.pt")
    parser.add_argument("--stop-model", default="models/stop-sign-model.pt")
    parser.add_argument("--index", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print controls without moving hardware")
    parser.add_argument("--max-throttle", type=float, default=0.05)
    parser.add_argument("--timeout", type=float, default=0.35)
    args = parser.parse_args()
    if not 0 < args.max_throttle <= MAX_THROTTLE_CEILING:
        parser.error(
            f"--max-throttle must be greater than 0 and no more than {MAX_THROTTLE_CEILING}."
        )
    if args.timeout <= 0:
        parser.error("--timeout must be greater than zero.")
    return args


def main():
    signal.signal(signal.SIGTERM, _handle_shutdown_signal)
    args = parse_args()

    torch.set_num_threads(1)
    device = torch.device("cpu")

    lane_model, lane_image_size, lane_mean, lane_std = load_lane_checkpoint(
        args.lane_model, device
    )
    stop_model, stop_image_size, stop_mean, stop_std = load_stop_sign_checkpoint(
        args.stop_model, device
    )

    cfg = load_config()
    cam_cfg = cfg.camera
    stop_cfg = cfg.stop_sign
    obstacle_cfg = cfg.obstacle
    steering_limit = float(cfg.car.max_steering)
    throttle_limit = min(args.max_throttle, float(cfg.car.max_throttle))

    # Gates in increasing precedence: obstacle avoidance outranks stop signs.
    gates = build_gates(stop_cfg, obstacle_cfg)

    car = MockCar() if args.dry_run else CarAdapter()
    distance_sensor, sensor_is_real = build_distance_sensor(not args.dry_run, obstacle_cfg)

    camera = None
    watchdog = None
    try:
        camera = Camera(
            width=cam_cfg.width,
            height=cam_cfg.height,
            fps=cam_cfg.fps,
            opencv_index=args.index,
            rotate_180=cam_cfg.rotate_180,
        )

        # Warm up camera and both models before the watchdog's timer starts:
        # the first inference cycle (camera start + lazy PyTorch init) can
        # take several seconds, which would otherwise trip the watchdog
        # before the loop ever issues a control.
        warmup_started = time.monotonic()
        warmup_frame = camera.read()
        perceive_frame(
            warmup_frame, lane_model, lane_image_size, lane_mean, lane_std,
            stop_model, stop_image_size, stop_mean, stop_std,
        )
        print(f"Perception warmed up in {time.monotonic() - warmup_started:.2f}s.")

        if not args.dry_run:
            watchdog = ControlWatchdog(car, args.timeout)

        print(
            f"Lane model: {args.lane_model} (image {lane_image_size}) | "
            f"Stop model: {args.stop_model} (image {stop_image_size})"
        )
        obstacle_gate = next(
            (gate for gate in gates if isinstance(gate, ObstacleGate)), None
        )
        print(
            f"Stop-sign gate: threshold={stop_cfg.probability_threshold} "
            f"debounce={stop_cfg.debounce_frames} frame(s) hold={stop_cfg.hold_seconds}s "
            f"cooldown={stop_cfg.cooldown_seconds}s | "
            + (
                f"Obstacle gate: stop<={obstacle_cfg.stop_cm}cm "
                f"creep<={obstacle_cfg.slow_cm}cm "
                f"creep_throttle={obstacle_cfg.creep_throttle} | "
                if obstacle_gate
                else "Obstacle gate: disabled | "
            )
            + f"Distance sensor: {'HC-SR04' if sensor_is_real else 'mock'} | "
            f"max_steering={steering_limit:.2f} max_throttle={throttle_limit:.2f}"
        )
        while True:
            cycle_started = time.monotonic()
            frame = camera.read()

            steering, throttle, stop_probability = perceive_frame(
                frame, lane_model, lane_image_size, lane_mean, lane_std,
                stop_model, stop_image_size, stop_mean, stop_std,
            )
            distance_cm = distance_sensor.read_cm()

            snapshot = PerceptionSnapshot(
                stop_probability=stop_probability,
                distance_cm=distance_cm,
            )
            throttle, limiting_reason = limit_throttle(throttle, gates, snapshot)
            steering = max(-steering_limit, min(steering_limit, steering))
            throttle = max(0.0, min(throttle_limit, throttle))

            if watchdog:
                watchdog.set_controls(steering, throttle)
            else:
                car.set_controls(steering, throttle)
            print(
                f"prediction steering={steering:+.3f} throttle={throttle:+.3f} "
                f"stop_prob={stop_probability:.2f} dist={distance_cm if distance_cm is None else round(distance_cm)}cm "
                f"{('[{}]'.format(limiting_reason) if limiting_reason else '')} "
                f"cycle={time.monotonic() - cycle_started:.3f}s"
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
            try:
                if distance_sensor:
                    distance_sensor.close()
            finally:
                if camera:
                    camera.close()


if __name__ == "__main__":
    main()
