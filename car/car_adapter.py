"""
Generic car adapter using robot-hat library (PCA9685 via I2C).

Hardware: Any car with PCA9685 servo driver on I2C (address 0x40)
- Steering servo: PWM channel 0 (P0)
- ESC/motor: PWM channel 1 (P1)

Calibration: Run the test scripts in PI_SETUP.md to find your values,
then update the constants below.
"""
from .interface import CarInterface


class CarAdapter(CarInterface):
    """
    Normalized [-1, 1] steering/throttle interface for generic car.
    
    Steering: -1.0 = full left, 0.0 = center, +1.0 = full right
    Throttle: -1.0 = full reverse, 0.0 = stopped, +1.0 = full forward
    """

    # === CALIBRATION CONSTANTS — UPDATE THESE FOR YOUR CAR ===
    # Steering servo (PWM channel 0)
    STEERING_CHANNEL = "P0"
    STEERING_CENTER_PWM = 380      # PWM pulse width for straight ahead
    STEERING_LEFT_PWM = 280        # PWM pulse width for full left lock
    STEERING_RIGHT_PWM = 480       # PWM pulse width for full right lock

    # Throttle/ESC (PWM channel 1)
    THROTTLE_CHANNEL = "P1"
    THROTTLE_NEUTRAL_PWM = 380     # PWM pulse width for stopped
    THROTTLE_FORWARD_MAX_PWM = 450 # PWM pulse width for max forward
    THROTTLE_REVERSE_MAX_PWM = 310 # PWM pulse width for max reverse

    # Safety limits (also enforced in config.yaml)
    MAX_STEERING = 0.65            # Limit steering to ±65% of range
    MAX_THROTTLE = 0.15            # Limit throttle to 15% of range

    def __init__(self):
        # Import hardware library here (not at module level)
        try:
            from robot_hat import PWM
        except ImportError as e:
            raise RuntimeError(
                "robot-hat not installed. Run: pip install robot-hat"
            ) from e

        self._pwm = PWM

        # Initialize steering servo
        self._steering = self._pwm(self.STEERING_CHANNEL)
        self._steering.freq(50)  # 50 Hz for standard servos

        # Initialize throttle/ESC
        self._throttle = self._pwm(self.THROTTLE_CHANNEL)
        self._throttle.freq(50)  # 50 Hz for ESC

        # Start in safe state
        self.stop()

    def _map_steering(self, steering: float) -> int:
        """Map normalized steering [-1, 1] → PWM pulse width."""
        # Clamp to configured max steering
        steering = max(-self.MAX_STEERING, min(self.MAX_STEERING, steering))

        if steering >= 0:
            # Right turn: center → right max
            pwm = int(self.STEERING_CENTER_PWM +
                      steering * (self.STEERING_RIGHT_PWM - self.STEERING_CENTER_PWM))
        else:
            # Left turn: center → left max
            pwm = int(self.STEERING_CENTER_PWM +
                      steering * (self.STEERING_CENTER_PWM - self.STEERING_LEFT_PWM))

        # Final safety clamp
        return max(self.STEERING_LEFT_PWM, min(self.STEERING_RIGHT_PWM, pwm))

    def _map_throttle(self, throttle: float) -> int:
        """Map normalized throttle [-1, 1] → PWM pulse width."""
        # Clamp to configured max throttle
        throttle = max(-self.MAX_THROTTLE, min(self.MAX_THROTTLE, throttle))

        if throttle >= 0:
            # Forward: neutral → forward max
            pwm = int(self.THROTTLE_NEUTRAL_PWM +
                      throttle * (self.THROTTLE_FORWARD_MAX_PWM - self.THROTTLE_NEUTRAL_PWM))
        else:
            # Reverse: neutral → reverse max
            pwm = int(self.THROTTLE_NEUTRAL_PWM +
                      throttle * (self.THROTTLE_NEUTRAL_PWM - self.THROTTLE_REVERSE_MAX_PWM))

        # Final safety clamp
        return max(self.THROTTLE_REVERSE_MAX_PWM, min(self.THROTTLE_FORWARD_MAX_PWM, pwm))

    def set_controls(self, steering: float, throttle: float) -> None:
        """
        Set steering and throttle.

        Args:
            steering: -1.0 (left) to +1.0 (right)
            throttle: -1.0 (reverse) to +1.0 (forward)
        """
        steer_pwm = self._map_steering(steering)
        throt_pwm = self._map_throttle(throttle)

        self._steering.pulse_width(steer_pwm)
        self._throttle.pulse_width(throt_pwm)

    def stop(self) -> None:
        """Immediate stop: center steering, neutral throttle."""
        self._steering.pulse_width(self.STEERING_CENTER_PWM)
        self._throttle.pulse_width(self.THROTTLE_NEUTRAL_PWM)

    def close(self) -> None:
        """Cleanup: stop and release PWM channels."""
        self.stop()
        # robot-hat PWM doesn't have explicit close, but stop is sufficient