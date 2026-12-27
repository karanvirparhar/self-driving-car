import sys
import time
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

from driving.drive_stop_aware import (
    ControlWatchdog,
    build_distance_sensor,
    build_gates,
    parse_args,
    perceive_frame,
    preprocess_frame,
)
from driving.gates import (
    ObstacleGate,
    PerceptionSnapshot,
    StopSignGate,
    limit_throttle,
)
from training.model import StopSignCNN


class StopSignGateTests(unittest.TestCase):
    def _gate(self, debounce=2, hold=0.05, cooldown=0.05):
        return StopSignGate(
            probability_threshold=0.5,
            debounce_frames=debounce,
            hold_seconds=hold,
            cooldown_seconds=cooldown,
        )

    def _snap(self, stop_probability):
        return PerceptionSnapshot(stop_probability=stop_probability)

    def test_consecutive_detections_trigger_stop_after_debounce(self):
        gate = self._gate(debounce=3)
        self.assertIsNone(gate.update(self._snap(0.9)))
        self.assertIsNone(gate.update(self._snap(0.9)))
        # A non-detection resets the consecutive count.
        self.assertIsNone(gate.update(self._snap(0.1)))
        self.assertIsNone(gate.update(self._snap(0.9)))
        self.assertIsNone(gate.update(self._snap(0.9)))
        decision = gate.update(self._snap(0.9))
        self.assertEqual(decision[1], 0.0)
        self.assertIn("stop sign", decision[0])
        self.assertEqual(gate.state, StopSignGate.HOLDING)

    def test_holding_then_resumes_then_cooldown_ignores_sign(self):
        gate = self._gate(debounce=1, hold=0.02, cooldown=0.02)
        self.assertIsNotNone(gate.update(self._snap(1.0)))

        # Still holding: keep stopping even though the sign is visible.
        decision = gate.update(self._snap(1.0))
        self.assertEqual(decision[1], 0.0)
        self.assertIn("holding", decision[0])

        time.sleep(0.03)
        # Hold elapsed: transition to cooldown and resume driving.
        self.assertIsNone(gate.update(self._snap(1.0)))
        self.assertEqual(gate.state, StopSignGate.COOLDOWN)

        # Cooldown ignores the still-visible sign.
        self.assertIsNone(gate.update(self._snap(1.0)))

        time.sleep(0.03)
        # Cooldown elapsed: a still-visible sign starts a fresh detection.
        decision = gate.update(self._snap(1.0))
        self.assertEqual(decision[1], 0.0)
        self.assertEqual(gate.state, StopSignGate.HOLDING)

    def test_single_spurious_detection_does_not_stop(self):
        gate = self._gate(debounce=3)
        self.assertIsNone(gate.update(self._snap(0.9)))
        self.assertIsNone(gate.update(self._snap(0.1)))
        self.assertIsNone(gate.update(self._snap(0.9)))
        self.assertIsNone(gate.update(self._snap(0.9)))

    def test_invalid_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            StopSignGate(1.5, 1, 1.0, 1.0)
        with self.assertRaises(ValueError):
            StopSignGate(0.5, 0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            StopSignGate(0.5, 1, -1.0, 1.0)


class PreprocessTests(unittest.TestCase):
    def test_preprocess_matches_training_shape_and_normalization(self):
        frame = np.full((8, 12, 3), 255, dtype=np.uint8)
        tensor = preprocess_frame(frame, [4, 6], [0.5] * 3, [0.5] * 3)

        self.assertEqual(tuple(tensor.shape), (1, 3, 4, 6))
        self.assertEqual(tensor.dtype, torch.float32)
        np.testing.assert_array_equal(
            tensor.numpy(), np.ones((1, 3, 4, 6), dtype=np.float32)
        )


class CliTests(unittest.TestCase):
    def test_defaults_enable_motors(self):
        with patch.object(sys, "argv", ["drive_stop_aware"]):
            args = parse_args()

        self.assertEqual(args.lane_model, "models/lane-following-model.pt")
        self.assertEqual(args.stop_model, "models/stop-sign-model.pt")
        self.assertFalse(args.dry_run)
        self.assertEqual(args.max_throttle, 0.05)

    def test_dry_run_flag_disables_motors(self):
        with patch.object(sys, "argv", ["drive_stop_aware", "--dry-run"]):
            args = parse_args()

        self.assertTrue(args.dry_run)

    def test_rejects_invalid_throttle(self):
        with patch.object(sys, "argv", ["drive_stop_aware", "--max-throttle", "0.6"]):
            with self.assertRaises(SystemExit):
                parse_args()


class StopSignModelTests(unittest.TestCase):
    def test_model_outputs_a_probability_logit(self):
        model = StopSignCNN()
        model.eval()
        x = torch.zeros(1, 3, 120, 160)
        with torch.no_grad():
            logit = model(x)
        self.assertEqual(tuple(logit.shape), (1, 1))
        self.assertTrue(torch.isfinite(logit).all())


class ObstacleGateTests(unittest.TestCase):
    def setUp(self):
        self.gate = ObstacleGate(stop_cm=40, slow_cm=80, creep_throttle=0.02)

    def _snapshot(self, distance_cm):
        return PerceptionSnapshot(distance_cm=distance_cm)

    def test_close_obstacle_stops_and_mid_distance_creeps(self):
        stop_reason, stop_cap = self.gate.update(self._snapshot(30))
        self.assertEqual(stop_cap, 0.0)
        self.assertIn("obstacle stop", stop_reason)

        creep_reason, creep_cap = self.gate.update(self._snapshot(60))
        self.assertEqual(creep_cap, 0.02)
        self.assertIn("obstacle creep", creep_reason)

        clear = self.gate.update(self._snapshot(120))
        self.assertIsNone(clear)

    def test_missing_reading_is_never_an_obstacle(self):
        self.assertIsNone(self.gate.update(self._snapshot(None)))

    def test_boundary_distances(self):
        self.assertEqual(self.gate.update(self._snapshot(40))[1], 0.0)
        self.assertEqual(self.gate.update(self._snapshot(80))[1], 0.02)

    def test_invalid_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            ObstacleGate(stop_cm=80, slow_cm=40)
        with self.assertRaises(ValueError):
            ObstacleGate(stop_cm=0, slow_cm=40)


class LimitThrottleTests(unittest.TestCase):
    def _gates(self, stop_debounce=1):
        return [
            StopSignGate(0.5, debounce_frames=stop_debounce, hold_seconds=1.0, cooldown_seconds=1.0),
            ObstacleGate(stop_cm=40, slow_cm=80, creep_throttle=0.02),
        ]

    def test_no_gate_opinion_passes_lane_throttle_through(self):
        snapshot = PerceptionSnapshot(stop_probability=0.0, distance_cm=200)
        self.assertEqual(limit_throttle(0.1, self._gates(), snapshot), (0.1, None))

    def test_lowest_cap_wins(self):
        snapshot = PerceptionSnapshot(stop_probability=0.9, distance_cm=30)
        gates = self._gates(stop_debounce=1)
        throttle, reason = limit_throttle(0.1, gates, snapshot)
        self.assertEqual(throttle, 0.0)
        self.assertIn("obstacle", reason)

    def test_equal_caps_report_the_later_gate(self):
        snapshot = PerceptionSnapshot(stop_probability=0.9, distance_cm=30)
        gates = self._gates(stop_debounce=1)
        throttle, reason = limit_throttle(0.1, gates, snapshot)
        self.assertEqual(throttle, 0.0)
        # Obstacle gate is listed last, so its reason wins the tie.
        self.assertIn("obstacle", reason)
        self.assertNotIn("stop sign", reason)

    def test_cap_above_lane_throttle_is_ignored(self):
        snapshot = PerceptionSnapshot(stop_probability=0.0, distance_cm=200)
        gates = [
            ObstacleGate(stop_cm=40, slow_cm=80, creep_throttle=0.5),
        ]
        self.assertEqual(limit_throttle(0.1, gates, snapshot), (0.1, None))


class PerceiveFrameTests(unittest.TestCase):
    def test_perceive_frame_runs_both_models_on_one_frame(self):
        import torch
        from training.model import DrivingCNN

        lane_model = DrivingCNN().eval()
        stop_model = StopSignCNN().eval()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)

        steering, throttle, stop_probability = perceive_frame(
            frame,
            lane_model, [120, 160], [0.5] * 3, [0.5] * 3,
            stop_model, [120, 160], [0.5] * 3, [0.5] * 3,
        )

        self.assertTrue(-1 <= steering <= 1)
        self.assertTrue(-1 <= throttle <= 1)
        self.assertTrue(0.0 <= stop_probability <= 1.0)


class BuildGatesTests(unittest.TestCase):
    def _stop_cfg(self):
        return types.SimpleNamespace(
            probability_threshold=0.5,
            debounce_frames=3,
            hold_seconds=2.0,
            cooldown_seconds=3.0,
        )

    def _obstacle_cfg(self, enabled=True):
        return types.SimpleNamespace(
            enabled=enabled,
            trig_pin=23,
            echo_pin=24,
            stop_cm=40,
            slow_cm=80,
            creep_throttle=0.02,
        )

    def test_obstacle_gate_included_when_enabled(self):
        gates = build_gates(self._stop_cfg(), self._obstacle_cfg(enabled=True))
        self.assertEqual(len(gates), 2)
        self.assertIsInstance(gates[0], StopSignGate)
        self.assertIsInstance(gates[1], ObstacleGate)

    def test_obstacle_gate_left_out_when_disabled(self):
        gates = build_gates(self._stop_cfg(), self._obstacle_cfg(enabled=False))
        self.assertEqual(len(gates), 1)
        self.assertIsInstance(gates[0], StopSignGate)

    def test_sensor_is_mock_when_gate_disabled_even_with_motors(self):
        sensor, is_real = build_distance_sensor(
            motors_enabled=True, obstacle_cfg=self._obstacle_cfg(enabled=False)
        )
        self.assertFalse(is_real)

    def test_sensor_is_mock_in_dry_run(self):
        sensor, is_real = build_distance_sensor(
            motors_enabled=False, obstacle_cfg=self._obstacle_cfg(enabled=True)
        )
        self.assertFalse(is_real)


class WatchdogTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
