"""
Generic car adapter using robot-hat v3+ (PCA9685 via I2C).

Hardware: Any car with PCA9685 servo driver on I2C (address 0x40)
- Steering servo: PWM channel 0
- ESC/motor: PWM channel 1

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

        # Initialize PCA9685
        try:
            from robot_hat import PCA9685
        except ImportError as e:
            raise RuntimeError(
                "robot-hat not installed. Run: pip install robot-hat"
            ) from e

        self.pca = PCA9685(address=0x40)
        self.pca.frequency = 50

        self.stop()

    def _pwm_to_duty(self, pulse_us):
        """Convert pulse width (µs) to PCA9685 duty cycle (0-65535)."""
        # 50Hz = 20ms period = 20000 µs
        return int(pulse_us / 20000 * 65535)

    def _map_steering(self, steering: float) -> int:
        """Map normalized steering [-1, 1] → PWM pulse width."""
        steering = max(-self.MAX_STEERING, min(self.MAX_STEERING, steering))

        if steering >= 0:
            pwm = int(self.STEERING_CENTER_PWM +
                      steering * (self.STEERING_RIGHT_PWM - self.STEERING_CENTER_PWM))
        else:
            pwm = int(self.STEERING_CENTER_PWM +
                      steering * (self.STEERING_CENTER_PWM - self.STEERING_LEFT_PWM))

        return max(self.STEERING_LEFT_PWM, min(self.STEERING_RIGHT_PWM, pwm))

    def _map_throttle(self, throttle: float) -> int:
        """Map normalized throttle [-1, 1] → PWM pulse width."""
        throttle = max(-self.MAX_THROTTLE, min(self.MAX_THROTTLE, throttle))

        if throttle >= 0:
            pwm = int(self.THROTTLE_NEUTRAL_PWM +
                      throttle * (self.THROTTLE_FORWARD_MAX_PWM - self.THROTTLE_NEUTRAL_PWM))
        else:
            pwm = int(self.THROTTLE_NEUTRAL_PWM +
                      throttle * (self.THROTTLE_NEUTRAL_PWM - self.THROTTLE_REVERSE_MAX_PWM))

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

        steer_duty = int(steer_pwm / 20000 * 65535)
        throt_duty = int(throt_pwm / 20000 * 65535)

        # Try different API approaches
        try:
            self.pca.set_pwm(self.STEERING_CHANNEL, 0, steer_duty)
            self.pca.set_pwm(self.THROTTLE_CHANNEL, 0, throt_duty)
        except AttributeError:
            try:
                self.pca.channels[self.STEERING_CHANNEL].duty_cycle = steer_duty
                self.pca.channels[self.THROTTLE_CHANNEL].duty_cycle = throt_duty
            except AttributeError:
                raise RuntimeError("Cannot find PCA9685 PWM channel API")

    def stop(self) -> None:
        """Immediate stop: center steering, neutral throttle."""
        steer_duty = int(self.STEERING_CENTER_PWM / 20000 * 65535)
        throt_duty = int(self.THROTTLE_NEUTRAL_PWM / 20000 * 65535)
        try:
            self.pca.set_pwm(self.STEERING_CHANNEL, 0, steer_duty)
            self.pca.set_pwm(self.THROTTLE_CHANNEL, 0, throt_duty)
        except AttributeError:
            try:
                self.pca.channels[self.STEERING_CHANNEL].duty_cycle = steer_duty
                self.pca.channels[self.THROTTLE_CHANNEL].duty_cycle = throt_duty
            except AttributeError:
                pass

    def close(self) -> None:
        """Cleanup: stop and release PWM channels."""
        self.stop()