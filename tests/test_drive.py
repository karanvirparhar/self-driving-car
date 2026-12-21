import sys
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

from driving.drive import ControlWatchdog, parse_args, preprocess_frame


class DrivingTests(unittest.TestCase):
    def test_max_throttle_defaults_to_040_and_rejects_values_above_cap(self):
        with patch.object(sys, "argv", ["drive"]):
            self.assertEqual(parse_args()[4], 0.4)

        with patch.object(sys, "argv", ["drive", "--max-throttle", "0.41"]):
            with self.assertRaisesRegex(ValueError, "no more than 0.4"):
                parse_args()

    def test_model_option_is_supported(self):
        with patch.object(
            sys, "argv", ["drive", "--model", "models/car.pt", "--enable-motors"]
        ):
            option = parse_args()

        self.assertEqual(option[0], "models/car.pt")
        self.assertTrue(option[3])

    def test_positional_model_path_is_not_accepted(self):
        with patch.object(sys, "argv", ["drive", "models/positional.pt"]):
            with self.assertRaises(SystemExit):
                parse_args()

    def test_checkpoint_option_is_not_accepted(self):
        with patch.object(sys, "argv", ["drive", "--checkpoint", "models/car.pt"]):
            with self.assertRaises(SystemExit):
                parse_args()

    def test_preprocessing_uses_checkpoint_size_and_normalization(self):
        frame = np.full((8, 12, 3), 255, dtype=np.uint8)
        tensor = preprocess_frame(frame, [4, 6], [0.5] * 3, [0.5] * 3)

        self.assertEqual(tuple(tensor.shape), (1, 3, 4, 6))
        self.assertEqual(tensor.dtype, torch.float32)
        np.testing.assert_array_equal(
            tensor.numpy(), np.ones((1, 3, 4, 6), dtype=np.float32)
        )

    def test_watchdog_stops_car_when_inference_stalls(self):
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
