#!/usr/bin/env python3
"""Serve a local web interface for gamepad and PWM calibration."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import threading
import yaml

from config import MAX_STEERING_CEILING, MAX_THROTTLE_CEILING


ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"
LOCAL_CONFIG_PATH = ROOT / "config.local.yaml"
PAGE_PATH = Path(__file__).with_name("calibrate_web.html")
PWM_PERIOD_US = 20_000
PWM_COUNTS = 4096
ARM_TEST_THROTTLE = 0.05
ARM_TEST_DURATION_S = 0.25
LIVE_GAMEPAD_TIMEOUT_S = 0.75


def _apply_deadzone(value, deadzone):
    if abs(value) < deadzone:
        return 0.0
    return (1 if value > 0 else -1) * (abs(value) - deadzone) / (1 - deadzone)


class GamepadReader:
    def __init__(self):
        self.lock = threading.Lock()
        self.pygame = None
        self.joysticks = []

    def read(self, device_index):
        try:
            import pygame
        except ImportError as exc:
            return {"error": f"pygame is unavailable: {exc}", "devices": [], "axes": [], "buttons": []}

        with self.lock:
            if self.pygame is None:
                pygame.init()
                pygame.joystick.init()
                self.pygame = pygame

            pygame.event.pump()
            count = pygame.joystick.get_count()
            if len(self.joysticks) != count:
                for joystick in self.joysticks:
                    joystick.quit()
                self.joysticks = []
                for index in range(count):
                    joystick = pygame.joystick.Joystick(index)
                    joystick.init()
                    self.joysticks.append(joystick)

            devices = [{
                "index": index,
                "name": joystick.get_name(),
                "axes_count": joystick.get_numaxes(),
                "buttons_count": joystick.get_numbuttons(),
            } for index, joystick in enumerate(self.joysticks)]

            if device_index >= len(self.joysticks):
                return {"devices": devices, "axes": [], "buttons": []}

            joystick = self.joysticks[device_index]
            axes = [round(joystick.get_axis(i), 3) for i in range(joystick.get_numaxes())]
            buttons = [bool(joystick.get_button(i)) for i in range(joystick.get_numbuttons())]
            return {"devices": devices, "axes": axes, "buttons": buttons}


GAMEPAD_READER = GamepadReader()


def _merge(base, override):
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def read_config():
    with CONFIG_PATH.open(encoding="utf-8") as file:
        base = yaml.safe_load(file) or {}
    if LOCAL_CONFIG_PATH.exists():
        with LOCAL_CONFIG_PATH.open(encoding="utf-8") as file:
            local = yaml.safe_load(file) or {}
    else:
        local = {}
    return _merge(base, local), local


def save_local_config(local):
    temporary_path = LOCAL_CONFIG_PATH.with_suffix(".yaml.tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(local, file, default_flow_style=False, sort_keys=False)
    temporary_path.replace(LOCAL_CONFIG_PATH)


def count_to_us(count):
    return round(int(count) * PWM_PERIOD_US / PWM_COUNTS)


def us_to_count(pulse_us):
    return round(int(pulse_us) * PWM_COUNTS / PWM_PERIOD_US)


def _read_gamepad(device_index):
    return GAMEPAD_READER.read(device_index)


class HardwareSession:
    def __init__(self):
        self.steering_pca = None
        self.motor_pca = None
        self.lock = threading.Lock()
        self.reset_timer = None
        self.timer_generation = 0
        self.live_gamepad = False

    @property
    def armed(self):
        return self.steering_pca is not None and self.motor_pca is not None

    def _write_steering(self, channel, count):
        if not 0 <= count < PWM_COUNTS:
            raise ValueError(f"PWM count must be between 0 and {PWM_COUNTS - 1}.")
        self.steering_pca.set_pwm(channel, 0, count)

    def _reset_locked(self, car):
        if not self.armed:
            return
        self._stop_motors_locked(car)
        self._write_steering(int(car["steering_channel"]), int(car["steering_center_pwm"]))

    def _stop_motors_locked(self, car):
        errors = []
        pwm_channels = (
            int(car["left_motor_pwm_channel"]),
            int(car["right_motor_pwm_channel"]),
        )
        direction_channels = (
            int(car["left_motor_in1_channel"]),
            int(car["left_motor_in2_channel"]),
            int(car["right_motor_in1_channel"]),
            int(car["right_motor_in2_channel"]),
        )
        for channel in pwm_channels:
            try:
                self.motor_pca.set_pwm(channel, 0, 4096)
            except Exception as exc:
                errors.append(f"PWM channel {channel}: {exc}")
        for channel in direction_channels:
            try:
                self.motor_pca.set_pwm(channel, 0, 4096)
            except Exception as exc:
                errors.append(f"direction channel {channel}: {exc}")
        if errors:
            raise RuntimeError("Could not fully stop car motors: " + "; ".join(errors))

    def _open_locked(self, car):
        if self.armed:
            return
        try:
            from robot_hat import PCA9685
        except ImportError as exc:
            raise RuntimeError("robot-hat is not installed; install requirements-pi.txt on the Pi.") from exc

        self.steering_pca = PCA9685(address=int(car["steering_driver_address"]))
        try:
            self.motor_pca = PCA9685(address=int(car["motor_driver_address"]))
            self.steering_pca.set_pwm_freq(50)
            self.motor_pca.set_pwm_freq(50)
            self._reset_locked(car)
        except Exception:
            if self.motor_pca is not None:
                try:
                    self._stop_motors_locked(car)
                except Exception as stop_error:
                    print(f"[calibration] Could not stop motors after hardware setup failure: {stop_error}")
                self.motor_pca.close()
                self.motor_pca = None
            self.steering_pca.close()
            self.steering_pca = None
            raise

    def _schedule_disarm_locked(self, car, delay):
        self.timer_generation += 1
        self.reset_timer = threading.Timer(
            delay, self._timed_disarm, args=(car, self.timer_generation)
        )
        self.reset_timer.daemon = True
        self.reset_timer.start()

    def start_gamepad_test(self, car, gamepad, mapping, wheels_lifted):
        if wheels_lifted is not True:
            raise ValueError("Confirm that the drive wheels are lifted before enabling gamepad control.")
        axes = gamepad.get("axes", [])
        throttle_axis = int(mapping["throttle_axis"])
        if not axes or throttle_axis >= len(axes):
            raise RuntimeError("No configured throttle axis is available on the gamepad.")
        initial_throttle = float(axes[throttle_axis])
        if mapping["throttle_invert"]:
            initial_throttle = -initial_throttle
        if abs(_apply_deadzone(initial_throttle, float(mapping["deadzone"]))) > 0.05:
            raise ValueError("Release the throttle control before starting the gamepad test.")
        with self.lock:
            try:
                self._open_locked(car)
                if self.reset_timer:
                    self.reset_timer.cancel()
                    self.reset_timer = None
                self.live_gamepad = True
                self._schedule_disarm_locked(car, LIVE_GAMEPAD_TIMEOUT_S)
            except Exception:
                self._disarm_locked(car)
                raise

    def update_gamepad(self, gamepad, mapping, car):
        with self.lock:
            if not self.live_gamepad:
                return False
            try:
                axes = gamepad.get("axes", [])
                buttons = gamepad.get("buttons", [])
                if not axes:
                    self._disarm_locked(car)
                    return False

                steering_axis = int(mapping["steering_axis"])
                throttle_axis = int(mapping["throttle_axis"])
                stop_button = int(mapping["emergency_stop_button"])
                quit_button = int(mapping["quit_button"])
                if max(steering_axis, throttle_axis) >= len(axes):
                    self._disarm_locked(car)
                    return False
                if quit_button < len(buttons) and buttons[quit_button]:
                    self._disarm_locked(car)
                    return False

                deadzone = float(mapping["deadzone"])
                steering_value = float(axes[steering_axis])
                throttle_value = float(axes[throttle_axis])
                if mapping["steering_invert"]:
                    steering_value = -steering_value
                if mapping["throttle_invert"]:
                    throttle_value = -throttle_value
                steering = _apply_deadzone(steering_value, deadzone)
                throttle = _apply_deadzone(throttle_value, deadzone)
                if stop_button < len(buttons) and buttons[stop_button]:
                    throttle = 0.0

                max_steering = float(car["max_steering"])
                steering = max(-max_steering, min(max_steering, steering))
                position = steering / max_steering
                center = int(car["steering_center_pwm"])
                if position >= 0:
                    steering_count = round(
                        center + position * (int(car["steering_right_pwm"]) - center)
                    )
                else:
                    steering_count = round(
                        center + position * (center - int(car["steering_left_pwm"]))
                    )
                self._write_steering(int(car["steering_channel"]), steering_count)
                max_throttle = float(car["max_throttle"])
                throttle = max(-max_throttle, min(max_throttle, throttle))
                if throttle == 0:
                    self._stop_motors_locked(car)
                else:
                    self._set_motor_throttle(car, throttle)

                self._schedule_disarm_locked(car, LIVE_GAMEPAD_TIMEOUT_S)
                return True
            except Exception:
                self._disarm_locked(car)
                raise

    def test_wheels_motors(self, car, wheels_lifted):
        if wheels_lifted is not True:
            raise ValueError("Confirm that the drive wheels are lifted before testing the motors.")
        with self.lock:
            try:
                if self.live_gamepad:
                    raise RuntimeError("Stop the live gamepad test before running the motor pulse test.")
                self._open_locked(car)
                if self.reset_timer:
                    self.reset_timer.cancel()
                    self.reset_timer = None
                self._set_motor_throttle(
                    car, min(ARM_TEST_THROTTLE, float(car["max_throttle"]))
                )
                self._schedule_disarm_locked(car, ARM_TEST_DURATION_S)
            except Exception:
                self._disarm_locked(car)
                raise

    def _set_motor_throttle(self, car, throttle):
        duty = round(abs(throttle) * 4095)
        forward = throttle >= 0
        motors = (
            (
                int(car["left_motor_in1_channel"]),
                int(car["left_motor_in2_channel"]),
                int(car["left_motor_pwm_channel"]),
                forward,
            ),
            (
                int(car["right_motor_in1_channel"]),
                int(car["right_motor_in2_channel"]),
                int(car["right_motor_pwm_channel"]),
                not forward,
            ),
        )
        for in1, in2, pwm, motor_forward in motors:
            self.motor_pca.set_pwm(pwm, 0, 4096)
            self.motor_pca.set_pwm(
                in1, 4096 if motor_forward else 0, 0 if motor_forward else 4096
            )
            self.motor_pca.set_pwm(
                in2, 0 if motor_forward else 4096, 4096 if motor_forward else 0
            )
            self.motor_pca.set_pwm(pwm, 0, duty)

    def preview(self, axis, value, config):
        car = config["car"]
        if axis == "steering":
            pulse_us = int(value)
            if not 900 <= pulse_us <= 2500:
                raise ValueError("Steering preview must be between 900 and 2500 microseconds.")
            count = us_to_count(pulse_us)
            if not 0 <= count < PWM_COUNTS:
                raise ValueError("Steering PWM count is outside the PCA9685 range.")
        else:
            throttle = float(value)
            if axis != "throttle":
                raise ValueError("axis must be 'steering' or 'throttle'.")
            if not abs(throttle) <= float(car["max_throttle"]) <= MAX_THROTTLE_CEILING:
                raise ValueError("Motor test exceeds the configured max_throttle safety limit.")

        with self.lock:
            try:
                if self.live_gamepad:
                    raise RuntimeError("Stop the live gamepad test before running a PWM preview.")
                self._open_locked(car)
                if self.reset_timer:
                    self.reset_timer.cancel()
                    self.reset_timer = None
                self._stop_motors_locked(car)
                if axis == "steering":
                    self._write_steering(int(car["steering_channel"]), count)
                elif throttle == 0:
                    self._stop_motors_locked(car)
                else:
                    self._set_motor_throttle(car, throttle)
                self._schedule_disarm_locked(car, 0.75)
            except Exception:
                self._disarm_locked(car)
                raise

    def _timed_disarm(self, car, generation):
        with self.lock:
            if generation != self.timer_generation:
                return
            self.reset_timer = None
            self._disarm_locked(car)

    def _disarm_locked(self, car):
        self.live_gamepad = False
        self.timer_generation += 1
        if self.reset_timer:
            self.reset_timer.cancel()
            self.reset_timer = None
        if self.steering_pca is not None or self.motor_pca is not None:
            try:
                self._reset_locked(car)
            finally:
                try:
                    if self.motor_pca is not None:
                        self.motor_pca.close()
                finally:
                    self.motor_pca = None
                    if self.steering_pca is not None:
                        self.steering_pca.close()
                    self.steering_pca = None

    def disarm(self, car):
        with self.lock:
            self._disarm_locked(car)


HARDWARE = HardwareSession()


class CalibrationHandler(BaseHTTPRequestHandler):
    def _send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            try:
                body = PAGE_PATH.read_bytes()
            except OSError as exc:
                self._send_json(500, {"error": f"Could not read calibration page: {exc}"})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/api/state":
            try:
                config, _ = read_config()
                gamepad_config = config["gamepad"]
                gamepad = _read_gamepad(int(gamepad_config["device_index"]))
                HARDWARE.update_gamepad(gamepad, gamepad_config, config["car"])
                car = config["car"]
                self._send_json(200, {
                    "gamepad": gamepad,
                    "gamepad_config": gamepad_config,
                    "car": car,
                    "steering_pulses_us": {
                        key: count_to_us(car[key])
                        for key in (
                            "steering_center_pwm", "steering_left_pwm",
                            "steering_right_pwm",
                        )
                    },
                    "armed": HARDWARE.armed,
                    "live_gamepad": HARDWARE.live_gamepad,
                    "live_gamepad_timeout_s": LIVE_GAMEPAD_TIMEOUT_S,
                })
            except (OSError, KeyError, TypeError, ValueError, RuntimeError, yaml.YAMLError) as exc:
                self._send_json(500, {"error": f"Could not read calibration state: {exc}"})
            return

        self._send_json(404, {"error": "Not found."})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 16_384:
                raise ValueError("Request body must be between 1 and 16384 bytes.")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("Request body must be a JSON object.")

            config, local = read_config()
            if self.path == "/api/gamepad/start":
                mapping = config["gamepad"]
                gamepad = _read_gamepad(int(mapping["device_index"]))
                HARDWARE.start_gamepad_test(
                    config["car"], gamepad, mapping, data.get("wheels_lifted")
                )
                self._send_json(200, {
                    "ok": True,
                    "live_gamepad": True,
                    "timeout_s": LIVE_GAMEPAD_TIMEOUT_S,
                })
            elif self.path == "/api/gamepad/stop":
                HARDWARE.disarm(config["car"])
                self._send_json(200, {"ok": True, "live_gamepad": False})
            elif self.path == "/api/test-wheels":
                HARDWARE.test_wheels_motors(config["car"], data.get("wheels_lifted"))
                self._send_json(200, {
                    "ok": True,
                    "armed": HARDWARE.armed,
                    "motor_test_throttle": min(
                        ARM_TEST_THROTTLE, float(config["car"]["max_throttle"])
                    ),
                    "motor_test_duration_s": ARM_TEST_DURATION_S,
                })
            elif self.path == "/api/preview":
                value = data.get("pulse_us") if data.get("axis") == "steering" else data.get("throttle")
                HARDWARE.preview(data.get("axis"), value, config)
                self._send_json(200, {"ok": True})
            elif self.path == "/api/save/car":
                self._save_car(data, local)
                self._send_json(200, {"ok": True})
            elif self.path == "/api/save/gamepad":
                self._save_gamepad(data, local)
                self._send_json(200, {"ok": True})
            else:
                self._send_json(404, {"error": "Not found."})
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": str(exc)})
        except (OSError, RuntimeError, yaml.YAMLError) as exc:
            self._send_json(500, {"error": str(exc)})
        except Exception as exc:
            print(f"[calibration] Request failed: {type(exc).__name__}: {exc}")
            self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    def _save_car(self, data, local):
        pulse_fields = {
            "steering_center_pwm": "steering_center_us",
            "steering_left_pwm": "steering_left_us",
            "steering_right_pwm": "steering_right_us",
        }
        car = local.setdefault("car", {})
        values = {}
        for config_key, form_key in pulse_fields.items():
            pulse_us = int(data[form_key])
            if not 900 <= pulse_us <= 2500:
                raise ValueError(f"{form_key} must be between 900 and 2500 microseconds.")
            values[config_key] = us_to_count(pulse_us)

        low_steer, high_steer = sorted((
            values["steering_left_pwm"], values["steering_right_pwm"]
        ))
        if not low_steer < values["steering_center_pwm"] < high_steer:
            raise ValueError("Steering center must be between the left and right endpoints.")
        for key, ceiling in (
            ("max_steering", MAX_STEERING_CEILING),
            ("max_throttle", MAX_THROTTLE_CEILING),
        ):
            value = float(data[key])
            if not 0.0 < value <= ceiling:
                raise ValueError(
                    f"{key} must be greater than 0 and no more than {ceiling}."
                )
            values[key] = value

        car.update(values)
        save_local_config(local)

    def _save_gamepad(self, data, local):
        gamepad = local.setdefault("gamepad", {})
        for key in ("device_index", "steering_axis", "throttle_axis",
                    "emergency_stop_button", "quit_button"):
            value = int(data[key])
            if not 0 <= value <= 31:
                raise ValueError(f"{key} must be between 0 and 31.")
            gamepad[key] = value
        deadzone = float(data["deadzone"])
        if not 0.0 <= deadzone <= 0.5:
            raise ValueError("deadzone must be between 0 and 0.5.")
        gamepad["deadzone"] = deadzone
        for key in ("steering_invert", "throttle_invert"):
            gamepad[key] = bool(data[key])
        save_local_config(local)

    def log_message(self, format_string, *args):
        print(f"[calibration] {self.address_string()} - {format_string % args}")


def main():
    parser = argparse.ArgumentParser(description="Local web-based car calibration")
    parser.add_argument("--port", type=int, default=8760, help="Local web server port (default: 8760)")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535.")

    server = HTTPServer(("127.0.0.1", args.port), CalibrationHandler)
    print(f"Calibration UI: http://127.0.0.1:{args.port}")
    print("For access from another computer, forward this port over SSH.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping calibration server.")
    finally:
        server.server_close()
        try:
            config, _ = read_config()
            HARDWARE.disarm(config["car"])
        except (OSError, KeyError, TypeError, yaml.YAMLError) as exc:
            print(f"Could not reset PWM on exit: {exc}")


if __name__ == "__main__":
    main()
