"""HC-SR04 ultrasonic rangefinder driver.

The sensor needs a >10us trigger pulse on TRIG; ECHO goes high until the
sound burst returns, so pulse width / 2 * speed of sound = distance.

On a Raspberry Pi this uses RPi.GPIO. On any other platform (laptop dry
runs) Hcsr04DistanceSensor raises at construction; use
MockDistanceSensor instead.
"""
import time


SPEED_OF_SOUND_CM_PER_S = 34300.0


class Hcsr04DistanceSensor:
    """HC-SR04 driver (Raspberry Pi only; requires RPi.GPIO)."""
    def __init__(self, trig_pin, echo_pin, timeout_s=0.03):
        if not 0 < timeout_s <= 0.1:
            raise ValueError("timeout_s must be greater than 0 and at most 0.1.")
        self.trig_pin = int(trig_pin)
        self.echo_pin = int(echo_pin)
        self.timeout_s = float(timeout_s)
        if self.trig_pin == self.echo_pin:
            raise ValueError("TRIG and ECHO pins must be different.")
        try:
            import RPi.GPIO as GPIO
        except ImportError as exc:
            raise RuntimeError(
                "RPi.GPIO is not installed; the HC-SR04 sensor only works on a "
                "Raspberry Pi. Use MockDistanceSensor for dry runs."
            ) from exc
        self.GPIO = GPIO
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)
        GPIO.setup(self.trig_pin, GPIO.OUT, initial=GPIO.LOW)
        GPIO.setup(self.echo_pin, GPIO.IN)
        time.sleep(0.1)  # let the sensor settle

    def read_cm(self):
        """Return the distance in cm, or None if no echo arrives in time.

        A single lost ping (nothing within sensor range, or a soft read)
        returns None; the caller decides how to treat that. This driver
        deliberately does no averaging or retry loops: it is cheap enough
        to call every control cycle and the ObstacleGate treats None as
        "no reading", never as "obstacle".
        """
        GPIO = self.GPIO
        GPIO.output(self.trig_pin, GPIO.LOW)
        time.sleep(0.00002)
        GPIO.output(self.trig_pin, GPIO.HIGH)
        time.sleep(0.00001)
        GPIO.output(self.trig_pin, GPIO.LOW)

        deadline = time.monotonic() + self.timeout_s
        while GPIO.input(self.echo_pin) == 0:
            if time.monotonic() > deadline:
                return None
        pulse_start = time.monotonic()
        while GPIO.input(self.echo_pin) == 1:
            if time.monotonic() > deadline:
                return None
        pulse_width_s = time.monotonic() - pulse_start
        return pulse_width_s * SPEED_OF_SOUND_CM_PER_S / 2.0

    def close(self):
        try:
            self.GPIO.cleanup(self.trig_pin)
            self.GPIO.cleanup(self.echo_pin)
        except Exception:
            pass


class MockDistanceSensor:
    """In-memory stand-in; mostly returns a configurable 'far' reading."""

    def __init__(self, distance_cm=None, far_cm=400.0):
        if far_cm <= 0:
            raise ValueError("far_cm must be greater than zero.")
        self.distance_cm = distance_cm
        self.far_cm = float(far_cm)
        self.reads = 0

    def set_distance_cm(self, distance_cm):
        self.distance_cm = distance_cm

    def read_cm(self):
        self.reads += 1
        if self.distance_cm is None:
            return self.far_cm
        return float(self.distance_cm)

    def close(self):
        pass
