"""
Generic car adapter using robot-hat library (PCA9685 via I2C).

Hardware: Any car with PCA9685 servo driver on I2C (address 0x40)
- Steering servo: PWM channel 0 (P0)
- ESC/motor: PWM channel 1 (P1)

Calibration: Run `python -m tools.calibrate_pwm` to find your values.
Values are saved to config.local.yaml and loaded from config.
"""
from .interface import CarInterface
from config import load_config


class CarAdapter(CarInterface):
    """
    Normalized [-1, 1] steering/throttle interface for generic car.
    
    Steering: -1.0 = full left, 0.0 = center, +1.0 = full right
    Throttle: -1.0 = full reverse, 0.0 = stopped, +1.0 = full forward
    
    All calibration values loaded from config (config.yaml + config.local.yaml).
    """

    def __init__(self):
        # Load calibration from config
        cfg = load_config()
        car_cfg = cfg.car
        
        # Steering config
        self.STEERING_CHANNEL = car_cfg.steering_channel
        self.STEERING_CENTER_PWM = car_cfg.steering_center_pwm
        self.STEERING_LEFT_PWM = car_cfg.steering_left_pwm
        self.STEERING_RIGHT_PWM = car_cfg.steering_right_pwm
        
        # Throttle config
        self.THROTTLE_CHANNEL = car_cfg.throttle_channel
        self.THROTTLE_NEUTRAL_PWM = car_cfg.throttle_neutral_pwm
        self.THROTTLE_FORWARD_MAX_PWM = car_cfg.throttle_forward_max_pwm
        self.THROTTLE_REVERSE_MAX_PWM = car_cfg.throttle_reverse_max_pwm
        
        # Safety limits
        self.MAX_STEERING = car_cfg.max_steering
        self.MAX_THROTTLE = car_cfg.max_throttle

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