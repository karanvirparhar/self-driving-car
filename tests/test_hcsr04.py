import sys
import unittest
from unittest.mock import patch

from car.hcsr04 import Hcsr04DistanceSensor, MockDistanceSensor


class MockDistanceSensorTests(unittest.TestCase):
    def test_returns_configured_distance(self):
        sensor = MockDistanceSensor(distance_cm=42.0)
        self.assertEqual(sensor.read_cm(), 42.0)
        sensor.set_distance_cm(10.0)
        self.assertEqual(sensor.read_cm(), 10.0)
        sensor.close()

    def test_defaults_to_far_reading(self):
        sensor = MockDistanceSensor()
        self.assertEqual(sensor.read_cm(), 400.0)
        sensor.close()


class Hcsr04Tests(unittest.TestCase):
    def test_requires_rpi_gpio(self):
        # On a laptop RPi.GPIO is absent, so construction must fail cleanly.
        with patch.dict(sys.modules, {"RPi.GPIO": None}):
            with self.assertRaisesRegex(RuntimeError, "Raspberry Pi"):
                Hcsr04DistanceSensor(trig_pin=23, echo_pin=24)

    def test_rejects_bad_pins(self):
        with self.assertRaises(ValueError):
            Hcsr04DistanceSensor(trig_pin=23, echo_pin=23)


if __name__ == "__main__":
    unittest.main()
