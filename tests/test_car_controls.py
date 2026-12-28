import sys
import types
import time
import unittest
from unittest.mock import patch

from car.car_adapter import CarAdapter
from config import MAX_THROTTLE_CEILING
from recording.camera import Camera
from recording.controller import GamepadController
from recording.record import (
    CarWatchdog,
    DriveControls,
    MomentarySteering,
    drive_limits,
    parse_args,
)
from tools.calibrate_web import GamepadReader, HardwareSession


class FakePCA9685:
    def __init__(self, address):
        self.address = address
        self.calls = []
        self.frequency = None
        self.closed = False

    def set_pwm_freq(self, frequency):
        self.frequency = frequency

    def set_pwm(self, channel, on, off):
        self.calls.append((channel, on, off))

    def close(self):
        self.closed = True


class CarAdapterTests(unittest.TestCase):
    def setUp(self):
        self.boards = {}

        def create_board(address):
            board = FakePCA9685(address)
            self.boards[address] = board
            return board

        self.robot_hat = patch.dict(
            sys.modules, {"robot_hat": types.SimpleNamespace(PCA9685=create_board)}
        )
        self.robot_hat.start()
        car_config = types.SimpleNamespace(
            steering_driver_address=0x40,
            steering_channel=0,
            steering_center_pwm=380,
            steering_left_pwm=280,
            steering_right_pwm=480,
            motor_driver_address=0x60,
            left_motor_in1_channel=5,
            left_motor_in2_channel=6,
            left_motor_pwm_channel=7,
            right_motor_in1_channel=1,
            right_motor_in2_channel=2,
            right_motor_pwm_channel=0,
            max_steering=0.65,
            max_throttle=0.2,
        )
        self.config = patch(
            "car.car_adapter.load_config",
            return_value=types.SimpleNamespace(car=car_config),
        )
        self.config.start()
        self.car = CarAdapter()

    def tearDown(self):
        self.car.close()
        self.config.stop()
        self.robot_hat.stop()

    def test_steering_limits_map_to_calibrated_endpoints(self):
        self.assertEqual(self.car._map_steering(-0.65), 280)
        self.assertEqual(self.car._map_steering(0), 380)
        self.assertEqual(self.car._map_steering(0.65), 480)

    def test_forward_and_reverse_drive_both_motors(self):
        motor = self.boards[0x60]
        self.car.set_controls(0, 0.1)
        self.assertEqual(motor.calls[-8:], [
            (7, 0, 4096), (5, 4096, 0), (6, 0, 4096), (7, 0, 410),
            (0, 0, 4096), (1, 0, 4096), (2, 4096, 0), (0, 0, 410),
        ])

        self.car.set_controls(0, -0.1)
        self.assertEqual(motor.calls[-8:], [
            (7, 0, 4096), (5, 0, 4096), (6, 4096, 0), (7, 0, 410),
            (0, 0, 4096), (1, 4096, 0), (2, 0, 4096), (0, 0, 410),
        ])

    def test_throttle_is_capped_and_stop_disables_motor_outputs(self):
        motor = self.boards[0x60]
        self.car.set_controls(0, 1)
        self.assertEqual(motor.calls[-1], (0, 0, 819))
        self.car.stop()
        self.assertEqual(motor.calls[-6:], [
            (7, 0, 4096), (0, 0, 4096), (5, 0, 4096),
            (6, 0, 4096), (1, 0, 4096), (2, 0, 4096),
        ])


class CalibrationStopTests(unittest.TestCase):
    def test_wheel_motor_test_pulses_then_stops_and_disarms(self):
        boards = {}
        timers = []

        def create_board(address):
            board = FakePCA9685(address)
            boards[address] = board
            return board

        class FakeTimer:
            def __init__(self, interval, function, args):
                self.interval = interval
                self.function = function
                self.args = args
                self.daemon = False
                self.started = False

            def start(self):
                self.started = True
                timers.append(self)

            def cancel(self):
                pass

        car = {
            "steering_driver_address": 0x40,
            "steering_channel": 0,
            "steering_center_pwm": 380,
            "motor_driver_address": 0x60,
            "left_motor_in1_channel": 5,
            "left_motor_in2_channel": 6,
            "left_motor_pwm_channel": 7,
            "right_motor_in1_channel": 1,
            "right_motor_in2_channel": 2,
            "right_motor_pwm_channel": 0,
            "max_throttle": 0.2,
        }
        with patch.dict(
            sys.modules, {"robot_hat": types.SimpleNamespace(PCA9685=create_board)}
        ), patch("tools.calibrate_web.threading.Timer", FakeTimer):
            session = HardwareSession()
            session.test_wheels_motors(car, True)
            self.assertEqual(boards[0x60].calls[-1], (0, 0, round(0.05 * 4095)))
            self.assertEqual(len(timers), 1)
            self.assertEqual(timers[0].interval, 0.25)
            self.assertTrue(timers[0].started)

            timers[0].function(*timers[0].args)
            self.assertEqual(boards[0x60].calls[-6:], [
                (7, 0, 4096), (0, 0, 4096), (5, 0, 4096),
                (6, 0, 4096), (1, 0, 4096), (2, 0, 4096),
            ])
            self.assertFalse(session.armed)
            self.assertTrue(boards[0x40].closed)
            self.assertTrue(boards[0x60].closed)


class RecordingWatchdogTests(unittest.TestCase):
    def test_camera_rotates_frames_180_when_configured(self):
        import numpy as np

        class FakePicamera:
            def capture_array(self):
                return np.array([
                    [[255, 0, 0], [0, 255, 0]],
                    [[0, 0, 255], [255, 255, 255]],
                ], dtype=np.uint8)

        camera = Camera.__new__(Camera)
        camera._backend = "picamera2"
        camera._picam2 = FakePicamera()
        camera._cap = None
        camera.rotate_180 = True

        frame = camera.read()
        swapped = FakePicamera().capture_array()[:, :, ::-1]
        np.testing.assert_array_equal(frame, np.rot90(swapped, 2))

    def test_picamera_frames_are_converted_to_true_rgb(self):
        import numpy as np

        # Picamera2 "RGB888" arrays are B, G, R in memory; read() must
        # swap them so a red object stays red in saved images.
        class FakePicamera:
            def __init__(self):
                # memory order B, G, R: a "red" object is [0, 0, 255]
                self.array = np.full((2, 2, 3), 0, dtype=np.uint8)
                self.array[0, 0] = [0, 0, 255]

            def capture_array(self):
                return self.array

        fake = FakePicamera()

        camera = Camera.__new__(Camera)
        camera._backend = "picamera2"
        camera._picam2 = fake
        camera._cap = None
        camera.rotate_180 = False

        frame = camera.read()
        self.assertEqual(frame[0, 0].tolist(), [255, 0, 0])  # true RGB

    def test_busy_picamera_does_not_fall_back_to_opencv(self):
        fake_picamera2 = types.ModuleType("picamera2")

        class BusyPicamera2:
            def __init__(self):
                raise RuntimeError("Pipeline handler in use by another process")

        fake_picamera2.Picamera2 = BusyPicamera2
        with patch.object(Camera, "_is_raspberry_pi", return_value=True), \
                patch.dict(sys.modules, {"picamera2": fake_picamera2}), \
                patch("recording.camera.cv2.VideoCapture") as video_capture:
            with self.assertRaisesRegex(RuntimeError, "Another process may already be using it"):
                Camera()
        video_capture.assert_not_called()

    def test_record_cli_enables_motors_by_default(self):
        with patch("sys.argv", ["record.py", "--output", "data/manual-run"]):
            args = parse_args()
        self.assertFalse(args.dry_run)
        self.assertEqual(args.output, "data/manual-run")
        self.assertIsNone(args.max_throttle)

        with patch("sys.argv", ["record.py", "--dry-run"]):
            args = parse_args()
        self.assertTrue(args.dry_run)

    def test_record_cli_accepts_throttle_cap(self):
        with patch("sys.argv", ["record.py", "--max-throttle", "0.2"]):
            args = parse_args()
        self.assertEqual(args.max_throttle, 0.2)

        over = str(MAX_THROTTLE_CEILING + 0.01)
        with patch("sys.argv", ["record.py", "--max-throttle", over]):
            with self.assertRaises(SystemExit):
                parse_args()

    def test_drive_limits_use_config_caps_by_default(self):
        cfg = types.SimpleNamespace(
            car=types.SimpleNamespace(max_steering=0.7, max_throttle=0.5),
        )
        self.assertEqual(drive_limits(cfg), (0.7, 0.5))

    def test_drive_limits_throttle_cap_can_only_lower(self):
        cfg = types.SimpleNamespace(
            car=types.SimpleNamespace(max_steering=0.7, max_throttle=0.5),
        )
        # Lowering is honored.
        self.assertEqual(drive_limits(cfg, max_throttle=0.2), (0.7, 0.2))
        # Raising above the config cap is ignored.
        self.assertEqual(drive_limits(cfg, max_throttle=0.5), (0.7, 0.5))

    def test_watchdog_stops_car_when_control_updates_stall(self):
        class FakeCar:
            def __init__(self):
                self.commands = []
                self.stops = 0
                self.closed = False

            def set_controls(self, steering, throttle):
                self.commands.append((steering, throttle))

            def stop(self):
                self.stops += 1

            def close(self):
                self.closed = True

        car = FakeCar()
        watchdog = CarWatchdog(car, 0.1)
        try:
            watchdog.set_controls(0.5, 0.1)
            deadline = time.monotonic() + 1
            while car.stops == 0 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertGreaterEqual(car.stops, 1)
            watchdog.set_controls(-0.5, 0)
            self.assertEqual(car.commands, [(0.5, 0.1), (-0.5, 0)])
        finally:
            watchdog.close()
        self.assertTrue(car.closed)

    def test_momentary_steering_follows_stick_and_recenters(self):
        steering = MomentarySteering()

        # Follows the stick position directly, like an RC toy car.
        self.assertEqual(steering.update(0.4), 0.4)
        self.assertEqual(steering.update(-0.2), -0.2)

        # Released stick (with the deadzone filtering drift) -> straight.
        self.assertEqual(steering.update(0.0), 0.0)

        # Emergency stop also straightens.
        self.assertEqual(steering.update(0.5, reset=True), 0.0)

    def test_drive_hardware_stays_inactive_until_non_neutral_controls(self):
        class FakeCar:
            def __init__(self):
                self.commands = []
                self.closed = False

            def set_controls(self, steering, throttle):
                self.commands.append((steering, throttle))

            def stop(self):
                pass

            def close(self):
                self.closed = True

        created = []

        def make_car():
            car = FakeCar()
            created.append(car)
            return car

        drive = DriveControls(make_car, 0.2)
        drive.set_controls(0.0, 0.0)
        self.assertEqual(created, [])

        drive.set_controls(0.3, 0.0)
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0].commands, [(0.3, 0.0)])

        drive.set_controls(0.0, 0.0)
        self.assertEqual(created[0].commands[-1], (0.0, 0.0))
        drive.close()
        self.assertTrue(created[0].closed)

    def test_gamepad_reader_reuses_joystick_and_reports_live_button_state(self):
        joystick = FakeJoystick([0.0], [False])
        init_calls = []
        pump_calls = []

        class FakeJoystickModule:
            @staticmethod
            def init():
                init_calls.append("joystick")

            @staticmethod
            def get_count():
                return 1

            @staticmethod
            def Joystick(index):
                self.assertEqual(index, 0)
                return joystick

        fake_pygame = types.SimpleNamespace(
            init=lambda: init_calls.append("pygame"),
            joystick=FakeJoystickModule,
            event=types.SimpleNamespace(pump=lambda: pump_calls.append(True)),
        )
        joystick.quit = lambda: None
        reader = GamepadReader()
        with patch.dict(sys.modules, {"pygame": fake_pygame}):
            first = reader.read(0)
            joystick.buttons[0] = True
            second = reader.read(0)

        self.assertEqual(first["buttons"], [False])
        self.assertEqual(second["buttons"], [True])
        self.assertEqual(init_calls, ["pygame", "joystick"])
        self.assertEqual(len(pump_calls), 2)

    def test_live_gamepad_test_maps_controls_and_disarms_on_timeout(self):
        boards = {}
        timers = []

        def create_board(address):
            board = FakePCA9685(address)
            boards[address] = board
            return board

        class FakeTimer:
            def __init__(self, interval, function, args):
                self.interval = interval
                self.function = function
                self.args = args

            def start(self):
                timers.append(self)

            def cancel(self):
                pass

        car = {
            "steering_driver_address": 0x40,
            "steering_channel": 0,
            "steering_center_pwm": 380,
            "steering_left_pwm": 280,
            "steering_right_pwm": 480,
            "max_steering": 0.65,
            "max_throttle": 0.2,
            "motor_driver_address": 0x60,
            "left_motor_in1_channel": 5,
            "left_motor_in2_channel": 6,
            "left_motor_pwm_channel": 7,
            "right_motor_in1_channel": 1,
            "right_motor_in2_channel": 2,
            "right_motor_pwm_channel": 0,
        }
        mapping = {
            "steering_axis": 0,
            "throttle_axis": 4,
            "steering_invert": False,
            "throttle_invert": True,
            "deadzone": 0.1,
            "emergency_stop_button": 0,
            "quit_button": 7,
        }
        gamepad = {"axes": [0.8, 0, 0, 0, 0], "buttons": [False] * 8}
        with patch.dict(
            sys.modules, {"robot_hat": types.SimpleNamespace(PCA9685=create_board)}
        ), patch("tools.calibrate_web.threading.Timer", FakeTimer):
            session = HardwareSession()
            session.start_gamepad_test(car, gamepad, mapping, True)
            gamepad["axes"][4] = -0.5
            self.assertTrue(session.update_gamepad(gamepad, mapping, car))
            self.assertEqual(boards[0x40].calls[-1], (0, 0, 480))
            self.assertEqual(boards[0x60].calls[-1], (0, 0, round(0.2 * 4095)))
            timers[0].function(*timers[0].args)
            self.assertTrue(session.live_gamepad)

            gamepad["buttons"][0] = True
            self.assertTrue(session.update_gamepad(gamepad, mapping, car))
            self.assertEqual(boards[0x60].calls[-6:], [
                (7, 0, 4096), (0, 0, 4096), (5, 0, 4096),
                (6, 0, 4096), (1, 0, 4096), (2, 0, 4096),
            ])

            timers[-1].function(*timers[-1].args)
            self.assertFalse(session.live_gamepad)
            self.assertFalse(session.armed)
            self.assertTrue(boards[0x40].closed)
            self.assertTrue(boards[0x60].closed)

    def test_preview_opens_hardware_and_auto_disarms(self):
        boards = {}
        timers = []

        def create_board(address):
            board = FakePCA9685(address)
            boards[address] = board
            return board

        class FakeTimer:
            def __init__(self, interval, function, args):
                self.interval = interval
                self.function = function
                self.args = args
                self.daemon = False

            def start(self):
                timers.append(self)

            def cancel(self):
                pass

        car = {
            "steering_driver_address": 0x40,
            "steering_channel": 0,
            "steering_center_pwm": 380,
            "motor_driver_address": 0x60,
            "left_motor_in1_channel": 5,
            "left_motor_in2_channel": 6,
            "left_motor_pwm_channel": 7,
            "right_motor_in1_channel": 1,
            "right_motor_in2_channel": 2,
            "right_motor_pwm_channel": 0,
            "max_throttle": 0.2,
        }
        with patch.dict(
            sys.modules, {"robot_hat": types.SimpleNamespace(PCA9685=create_board)}
        ), patch("tools.calibrate_web.threading.Timer", FakeTimer):
            session = HardwareSession()
            session.preview("steering", 1500, {"car": car})
            self.assertTrue(session.armed)
            self.assertEqual(timers[0].interval, 0.75)
            timers[0].function(*timers[0].args)
            self.assertFalse(session.armed)
            self.assertTrue(boards[0x40].closed)
            self.assertTrue(boards[0x60].closed)


class FakeJoystick:
    def __init__(self, axes, buttons):
        self.axes = axes
        self.buttons = buttons

    def init(self):
        pass

    def quit(self):
        pass

    def get_name(self):
        return "Test gamepad"

    def get_axis(self, index):
        return self.axes[index]

    def get_numaxes(self):
        return len(self.axes)

    def get_button(self, index):
        return self.buttons[index]

    def get_numbuttons(self):
        return len(self.buttons)


class GamepadMappingTests(unittest.TestCase):
    def setUp(self):
        self.controller = GamepadController.__new__(GamepadController)
        self.controller.deadzone = 0.1
        self.controller.steering_axis = 0
        self.controller.throttle_axis = 4
        self.controller.steering_invert = False
        self.controller.throttle_invert = True
        self.controller.steering_center = 0.0
        self.controller.throttle_center = 0.0
        self.controller.emergency_stop_button = 0
        self.controller.quit_button = 7
        self.controller.record_start_button = 7
        self.controller.record_stop_button = 2
        self.controller.stop_sign_button = 3
        self.controller.no_stop_sign_button = 1
        self.controller.menu_drive_button = 0
        self.controller.menu_record_button = 1
        self.controller.joystick = FakeJoystick(
            [0.6, 0.0, 0.0, 0.0, 0.5], [False] * 8
        )
        self.pump = patch("recording.controller.pygame.event.pump")
        self.pump.start()

    def tearDown(self):
        self.pump.stop()

    def test_reference_axes_and_emergency_stop(self):
        state = self.controller.get_state()
        self.assertAlmostEqual(state.steering, (0.6 - 0.1) / 0.9)
        self.assertAlmostEqual(state.throttle, -(0.5 - 0.1) / 0.9)

        self.controller.joystick.buttons[0] = True
        state = self.controller.get_state()
        self.assertEqual(state.throttle, 0)
        self.assertTrue(state.emergency_stop)

    def test_start_and_x_buttons_control_recording_state(self):
        self.controller.joystick.buttons[7] = True
        self.assertTrue(self.controller.get_state().record_start)

        self.controller.joystick.buttons[7] = False
        self.controller.joystick.buttons[2] = True
        self.assertTrue(self.controller.get_state().record_stop)

    def test_menu_maps_a_to_drive_and_b_to_record(self):
        from tools.gamepad_launcher import action_for_state

        self.controller.joystick.buttons[0] = True
        state = self.controller.get_state()
        self.assertTrue(state.menu_drive)
        self.assertEqual(action_for_state(state), "drive")

        self.controller.joystick.buttons[0] = False
        self.controller.joystick.buttons[1] = True
        state = self.controller.get_state()
        self.assertTrue(state.menu_record)
        self.assertEqual(action_for_state(state), "record")

        self.controller.joystick.buttons[0] = True
        self.assertIsNone(action_for_state(self.controller.get_state()))

    def test_idle_trigger_axis_is_neutral_and_does_not_activate_motor_hardware(self):
        self.controller.throttle_center = -1.0
        self.controller.joystick.axes[0] = 0.0
        self.controller.joystick.axes[4] = -1.0
        state = self.controller.get_state()

        self.assertEqual(state.throttle, 0.0)
        created = []
        drive = DriveControls(lambda: created.append(object()), 0.2)
        drive.set_controls(state.steering, state.throttle)
        self.assertEqual(created, [])

        self.controller.joystick.axes[4] = -0.5
        state = self.controller.get_state()
        self.assertNotEqual(state.throttle, 0.0)


if __name__ == "__main__":
    unittest.main()
