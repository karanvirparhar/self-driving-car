import unittest

from recording.record_stop_sign_data import (
    NO_STOP_CLASS,
    STOP_CLASS,
    label_for_button_press,
)


class StopSignDataCaptureTests(unittest.TestCase):
    def test_saves_one_class_for_each_new_button_press(self):
        self.assertEqual(
            label_for_button_press(True, False, False, False), STOP_CLASS
        )
        self.assertIsNone(label_for_button_press(True, False, True, False))
        self.assertEqual(
            label_for_button_press(False, True, False, False), NO_STOP_CLASS
        )

    def test_simultaneous_button_presses_do_not_choose_a_class(self):
        self.assertIsNone(label_for_button_press(True, True, False, False))


if __name__ == "__main__":
    unittest.main()
