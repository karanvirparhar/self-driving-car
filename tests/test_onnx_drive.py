import sys
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

from driving.drive import ControlWatchdog as TorchControlWatchdog
from driving.drive import parse_args as parse_drive_args
from driving.drive import preprocess_frame as preprocess_torch_frame
from driving.drive_onnx import ControlWatchdog, parse_args, preprocess_frame


class OnnxDriveTests(unittest.TestCase):
    def test_pytorch_driver_accepts_model_option(self):
        with patch.object(
            sys, "argv", ["drive", "--model", "models/car.pt"]
        ):
            option = parse_drive_args()

        self.assertEqual(option[0], "models/car.pt")
        self.assertFalse(option[2])

    def test_pytorch_driver_preprocessing_uses_checkpoint_size_and_normalization(self):
        frame = np.full((8, 12, 3), 255, dtype=np.uint8)
        tensor = preprocess_torch_frame(frame, [4, 6], [0.5] * 3, [0.5] * 3)

        self.assertEqual(tuple(tensor.shape), (1, 3, 4, 6))
        self.assertEqual(tensor.dtype, torch.float32)
        np.testing.assert_array_equal(tensor.numpy(), np.ones((1, 3, 4, 6), dtype=np.float32))

    def test_preprocessing_matches_training_input_shape_and_normalization(self):
        frame = np.full((8, 12, 3), 255, dtype=np.uint8)
        tensor = preprocess_frame(frame, [4, 6], [0.5] * 3, [0.5] * 3)

        self.assertEqual(tensor.shape, (1, 3, 4, 6))
        self.assertEqual(tensor.dtype, np.float32)
        np.testing.assert_array_equal(tensor, np.ones((1, 3, 4, 6), dtype=np.float32))

    def test_cli_defaults_to_model_and_safe_throttle(self):
        with patch.object(sys, "argv", ["drive_onnx"]):
            args = parse_args()

        self.assertEqual(args.model, "models/lane-following-model.onnx")
        self.assertFalse(args.dry_run)
        self.assertEqual(args.max_throttle, 0.05)

    def test_cli_dry_run_selects_mock_controls(self):
        with patch.object(sys, "argv", ["drive_onnx", "--dry-run"]):
            args = parse_args()

        self.assertTrue(args.dry_run)

    def test_cli_accepts_model_option(self):
        with patch.object(
            sys, "argv", ["drive_onnx", "--model", "models/test.onnx"]
        ):
            args = parse_args()

        self.assertEqual(args.model, "models/test.onnx")

    def test_watchdog_stops_car_when_control_updates_stall(self):
        class FakeCar:
            def __init__(self):
                self.stops = 0
                self.closed = False

            def set_controls(self, steering, throttle):
                pass

            def stop(self):
                self.stops += 1

            def close(self):
                self.closed = True

        car = FakeCar()
        watchdog = ControlWatchdog(car, 0.05)
        try:
            deadline = time.monotonic() + 1
            while not watchdog.timed_out and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(watchdog.timed_out)
            with self.assertRaisesRegex(RuntimeError, "watchdog timeout"):
                watchdog.set_controls(0, 0)
        finally:
            watchdog.close()
        self.assertGreaterEqual(car.stops, 2)
        self.assertTrue(car.closed)

    def test_pytorch_watchdog_stops_car_when_inference_stalls(self):
        class FakeCar:
            def __init__(self):
                self.stops = 0
                self.closed = False

            def set_controls(self, steering, throttle):
                pass

            def stop(self):
                self.stops += 1

            def close(self):
                self.closed = True

        car = FakeCar()
        watchdog = TorchControlWatchdog(car, 0.05)
        try:
            watchdog.set_controls(0, 0.05)
            deadline = time.monotonic() + 1
            while not watchdog.timed_out and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(watchdog.timed_out)
            with self.assertRaisesRegex(RuntimeError, "watchdog timeout"):
                watchdog.set_controls(0, 0.05)
        finally:
            watchdog.close()
        self.assertGreaterEqual(car.stops, 2)
        self.assertTrue(car.closed)


if __name__ == "__main__":
    unittest.main()
