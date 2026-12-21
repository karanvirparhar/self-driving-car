"""Gamepad launcher for recording or autonomous driving."""
import subprocess
import signal
import sys
import time

from recording.controller import GamepadController


def _handle_shutdown_signal(_signum, _frame):
    raise KeyboardInterrupt


def action_for_state(state):
    """Return a menu action only when exactly one mode button is pressed."""
    if state.menu_drive == state.menu_record:
        return None
    return "drive" if state.menu_drive else "record"


def command_for_action(action):
    if action == "record":
        return [
            sys.executable,
            "-m",
            "recording.record",
            "--drive",
        ]
    if action == "drive":
        return [
            sys.executable,
            "-m",
            "driving.drive",
            "--model",
            "models/lane-following-model.pt",
            "--enable-motors",
            "--max-throttle",
            "0.05",
        ]
    raise ValueError(f"Unknown menu action: {action}")


def wait_for_mode_buttons_released(controller):
    while True:
        state = controller.get_state()
        if not state.menu_drive and not state.menu_record:
            return
        time.sleep(0.05)


def run_mode(command):
    process = subprocess.Popen(command)
    try:
        return process.wait()
    except KeyboardInterrupt:
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise RuntimeError("Selected mode did not stop cleanly after SIGTERM.")
        raise


def main():
    signal.signal(signal.SIGTERM, _handle_shutdown_signal)
    controller = None
    try:
        print(
            "Gamepad launcher: press B to record (confirms safety check) or "
            "A to drive models/lane-following-model.pt. Ctrl+C exits."
        )
        while True:
            controller = GamepadController()
            try:
                while True:
                    action = action_for_state(controller.get_state())
                    if action:
                        break
                    time.sleep(0.02)
            finally:
                controller.close()
                controller = None

            command = command_for_action(action)
            print(f"Launching {'recording' if action == 'record' else 'model driving'}...")
            return_code = run_mode(command)
            if return_code:
                print(f"Selected mode exited with status {return_code}.")

            controller = GamepadController()
            print("Release A and B to return to the menu.")
            wait_for_mode_buttons_released(controller)
            controller.close()
            controller = None
    except KeyboardInterrupt:
        print("\nExiting menu.")
    finally:
        if controller:
            controller.close()


if __name__ == "__main__":
    main()
