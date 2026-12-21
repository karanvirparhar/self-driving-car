import sys
import unittest

from tools.gamepad_launcher import command_for_action


class GamepadLauncherTests(unittest.TestCase):
    def test_b_mode_launches_drive_recording(self):
        self.assertEqual(
            command_for_action("record"),
            [
                sys.executable,
                "-m",
                "recording.record",
                "--drive",
            ],
        )

    def test_a_mode_launches_pytorch_model_with_motors_enabled(self):
        self.assertEqual(
            command_for_action("drive"),
            [
                sys.executable,
                "-m",
                "driving.drive",
                "--model",
                "models/lane-following-model.pt",
                "--enable-motors",
                "--max-throttle",
                "0.05",
            ],
        )


if __name__ == "__main__":
    unittest.main()
