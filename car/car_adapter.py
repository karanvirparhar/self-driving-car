"""Hardware adapter for the Waveshare car kit."""
from .interface import CarInterface
from config import MAX_STEERING_CEILING, MAX_THROTTLE_CEILING, load_config


class CarAdapter(CarInterface):
    """Control the front steering servo and TB6612FNG-driven rear motors."""

    def __init__(self):
        car = load_config().car
        self.STEERING_ADDRESS = int(car.steering_driver_address)
        self.STEERING_CHANNEL = int(car.steering_channel)
        self.STEERING_CENTER_PWM = int(car.steering_center_pwm)
        self.STEERING_LEFT_PWM = int(car.steering_left_pwm)
        self.STEERING_RIGHT_PWM = int(car.steering_right_pwm)
        self.MOTOR_ADDRESS = int(car.motor_driver_address)
        self.LEFT_MOTOR_IN1 = int(car.left_motor_in1_channel)
        self.LEFT_MOTOR_IN2 = int(car.left_motor_in2_channel)
        self.LEFT_MOTOR_PWM = int(car.left_motor_pwm_channel)
        self.RIGHT_MOTOR_IN1 = int(car.right_motor_in1_channel)
        self.RIGHT_MOTOR_IN2 = int(car.right_motor_in2_channel)
        self.RIGHT_MOTOR_PWM = int(car.right_motor_pwm_channel)
        self.MAX_STEERING = float(car.max_steering)
        self.MAX_THROTTLE = float(car.max_throttle)

        self._validate_config()

        try:
            from robot_hat import PCA9685
        except ImportError as exc:
            raise RuntimeError(
                "robot-hat not installed. Run: pip install robot-hat"
            ) from exc

        self.steering_pca = PCA9685(address=self.STEERING_ADDRESS)
        try:
            self.motor_pca = PCA9685(address=self.MOTOR_ADDRESS)
        except Exception:
            self.steering_pca.close()
            raise

        try:
            self.steering_pca.set_pwm_freq(50)
            self.motor_pca.set_pwm_freq(50)
            self.stop()
        except Exception:
            self.motor_pca.close()
            self.steering_pca.close()
            raise

    def _validate_config(self):
        if self.STEERING_ADDRESS == self.MOTOR_ADDRESS:
            raise ValueError("Steering and motor PCA9685 drivers must use different I2C addresses.")
        if not (0 <= self.STEERING_ADDRESS <= 0x7F and 0 <= self.MOTOR_ADDRESS <= 0x7F):
            raise ValueError("PCA9685 I2C addresses must be between 0x00 and 0x7F.")
        if not (0 <= self.STEERING_CHANNEL < 16):
            raise ValueError("steering_channel must be between 0 and 15.")
        motor_channels = (
            self.LEFT_MOTOR_IN1, self.LEFT_MOTOR_IN2, self.LEFT_MOTOR_PWM,
            self.RIGHT_MOTOR_IN1, self.RIGHT_MOTOR_IN2, self.RIGHT_MOTOR_PWM,
        )
        if any(not 0 <= channel < 16 for channel in motor_channels):
            raise ValueError("Motor PCA9685 channels must be between 0 and 15.")
        if len(set(motor_channels)) != len(motor_channels):
            raise ValueError("Each car motor input must use a distinct PCA9685 channel.")
        if not 0 < self.MAX_STEERING <= MAX_STEERING_CEILING:
            raise ValueError(
                f"car.max_steering must be greater than 0 and no more than {MAX_STEERING_CEILING}."
            )
        if not 0 < self.MAX_THROTTLE <= MAX_THROTTLE_CEILING:
            raise ValueError(
                f"car.max_throttle must be greater than 0 and no more than {MAX_THROTTLE_CEILING}."
            )

        steering_values = (
            self.STEERING_CENTER_PWM, self.STEERING_LEFT_PWM, self.STEERING_RIGHT_PWM
        )
        if any(not 0 <= value < 4096 for value in steering_values):
            raise ValueError("Steering PWM counts must be between 0 and 4095.")
        if not min(self.STEERING_LEFT_PWM, self.STEERING_RIGHT_PWM) < self.STEERING_CENTER_PWM < max(
            self.STEERING_LEFT_PWM, self.STEERING_RIGHT_PWM
        ):
            raise ValueError("Steering center must be between the left and right PWM limits.")

    def _map_steering(self, steering: float) -> int:
        """Map normalized steering to the calibrated PCA9685 count."""
        steering = max(-self.MAX_STEERING, min(self.MAX_STEERING, steering))
        position = steering / self.MAX_STEERING
        if position >= 0:
            return int(
                self.STEERING_CENTER_PWM
                + position * (self.STEERING_RIGHT_PWM - self.STEERING_CENTER_PWM)
            )
        return int(
            self.STEERING_CENTER_PWM
            + position * (self.STEERING_CENTER_PWM - self.STEERING_LEFT_PWM)
        )

    def _set_motor(self, in1: int, in2: int, pwm: int, forward: bool, duty: int):
        if duty == 0:
            self._stop_motor_outputs()
            return
        self.motor_pca.set_pwm(pwm, 0, 4096)
        self.motor_pca.set_pwm(in1, 4096 if forward else 0, 0 if forward else 4096)
        self.motor_pca.set_pwm(in2, 0 if forward else 4096, 4096 if forward else 0)
        self.motor_pca.set_pwm(pwm, 0, duty)

    def set_controls(self, steering: float, throttle: float) -> None:
        steering_pwm = self._map_steering(steering)
        throttle = max(-self.MAX_THROTTLE, min(self.MAX_THROTTLE, throttle))
        duty = round(abs(throttle) * 4095)
        forward = throttle >= 0

        self.steering_pca.set_pwm(self.STEERING_CHANNEL, 0, steering_pwm)
        self._set_motor(
            self.LEFT_MOTOR_IN1, self.LEFT_MOTOR_IN2,
            self.LEFT_MOTOR_PWM, forward, duty,
        )
        self._set_motor(
            self.RIGHT_MOTOR_IN1, self.RIGHT_MOTOR_IN2,
            self.RIGHT_MOTOR_PWM, not forward, duty,
        )

    def stop(self) -> None:
        """Center the steering and force both motor PWM outputs off."""
        self._stop_motor_outputs()
        self.steering_pca.set_pwm(self.STEERING_CHANNEL, 0, self.STEERING_CENTER_PWM)

    def _stop_motor_outputs(self):
        errors = []
        for channel in (self.LEFT_MOTOR_PWM, self.RIGHT_MOTOR_PWM):
            try:
                self.motor_pca.set_pwm(channel, 0, 4096)
            except Exception as exc:
                errors.append(f"PWM channel {channel}: {exc}")
        for channel in (
            self.LEFT_MOTOR_IN1, self.LEFT_MOTOR_IN2,
            self.RIGHT_MOTOR_IN1, self.RIGHT_MOTOR_IN2,
        ):
            try:
                self.motor_pca.set_pwm(channel, 0, 4096)
            except Exception as exc:
                errors.append(f"direction channel {channel}: {exc}")
        if errors:
            raise RuntimeError("Could not fully stop car motors: " + "; ".join(errors))

    def close(self) -> None:
        try:
            self.stop()
        finally:
            try:
                self.motor_pca.close()
            finally:
                self.steering_pca.close()
