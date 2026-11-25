#!/usr/bin/env python3
"""Interactive PWM calibration for steering and throttle.

Run on the Pi with wheels LIFTED:
    python -m tools.calibrate_pwm

This will guide you through finding the correct PWM values for your car
and save them to config.local.yaml (which overrides config.yaml).
"""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from robot_hat import PWM
except ImportError:
    print("ERROR: robot-hat not installed. Run: pip install robot-hat")
    sys.exit(1)

import yaml


CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"
LOCAL_CONFIG_PATH = Path(__file__).parent.parent / "config.local.yaml"


def load_config(path):
    if path.exists():
        with open(path) as f:
            return yaml.safe_load(f) or {}
    return {}


def save_config(path, data):
    with open(path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    print(f"Saved to {path}")


def get_input(prompt, default=None):
    """Get user input with optional default."""
    if default is not None:
        prompt = f"{prompt} [{default}]: "
    else:
        prompt = f"{prompt}: "
    val = input(prompt).strip()
    return val if val else default


def test_steering():
    """Interactive steering calibration."""
    print("\n" + "=" * 60)
    print("STEERING CALIBRATION (Channel P0)")
    print("=" * 60)
    print("Wheels must be LIFTED off the ground!")
    input("Press Enter to start...")

    s = PWM("P0")
    s.freq(50)

    # Test center
    print("\n--- Find CENTER (wheels straight) ---")
    center = 380
    while True:
        s.pulse_width(center)
        print(f"PWM {center} - Are wheels straight? (y/n/q to quit)")
        resp = input().strip().lower()
        if resp == "y":
            break
        elif resp == "q":
            return None
        try:
            center = int(resp)
        except ValueError:
            print("Enter a number or 'y'/'q'")

    # Test left
    print("\n--- Find FULL LEFT ---")
    left = 280
    while True:
        s.pulse_width(left)
        print(f"PWM {left} - At full left lock? (y/n)")
        resp = input().strip().lower()
        if resp == "y":
            break
        try:
            left = int(resp)
        except ValueError:
            print("Enter a number or 'y'")

    # Test right
    print("\n--- Find FULL RIGHT ---")
    right = 480
    while True:
        s.pulse_width(right)
        print(f"PWM {right} - At full right lock? (y/n)")
        resp = input().strip().lower()
        if resp == "y":
            break
        try:
            right = int(resp)
        except ValueError:
            print("Enter a number or 'y'")

    s.pulse_width(center)
    return {"center": center, "left": left, "right": right}


def test_throttle():
    """Interactive throttle calibration."""
    print("\n" + "=" * 60)
    print("THROTTLE CALIBRATION (Channel P1)")
    print("=" * 60)
    print("Wheels must be LIFTED off the ground!")
    input("Press Enter to start...")

    t = PWM("P1")
    t.freq(50)

    # Test neutral
    print("\n--- Find NEUTRAL (motor silent/stopped) ---")
    neutral = 380
    while True:
        t.pulse_width(neutral)
        print(f"PWM {neutral} - Motor silent? (y/n)")
        resp = input().strip().lower()
        if resp == "y":
            break
        try:
            neutral = int(resp)
        except ValueError:
            print("Enter a number or 'y'")

    # Test forward max
    print("\n--- Find MAX FORWARD (start low, be careful!) ---")
    print("ESC may need arming: try neutral -> slightly forward -> neutral")
    forward = 410
    while True:
        t.pulse_width(forward)
        print(f"PWM {forward} - Acceptable max forward? (y/n)")
        resp = input().strip().lower()
        if resp == "y":
            break
        try:
            forward = int(resp)
        except ValueError:
            print("Enter a number or 'y'")

    # Test reverse max
    print("\n--- Find MAX REVERSE ---")
    reverse = 350
    while True:
        t.pulse_width(reverse)
        print(f"PWM {reverse} - Acceptable max reverse? (y/n)")
        resp = input().strip().lower()
        if resp == "y":
            break
        try:
            reverse = int(resp)
        except ValueError:
            print("Enter a number or 'y'")

    t.pulse_width(neutral)
    return {"neutral": neutral, "forward": forward, "reverse": reverse}


def main():
    print("PWM Calibration Tool")
    print("====================")
    print("This will help you find the correct PWM values for your car.")
    print("Results will be saved to config.local.yaml")

    # Load existing config
    config = load_config(CONFIG_PATH)
    local_config = load_config(LOCAL_CONFIG_PATH)

    # Ensure car section exists
    if "car" not in config:
        config["car"] = {}

    # Steering
    if get_input("\nCalibrate steering? (y/n)", "y").lower() == "y":
        steer = test_steering()
        if steer:
            config["car"].update({
                "steering_channel": "P0",
                "steering_center_pwm": steer["center"],
                "steering_left_pwm": steer["left"],
                "steering_right_pwm": steer["right"],
            })
            print(f"Steering: center={steer['center']}, left={steer['left']}, right={steer['right']}")

    # Throttle
    if get_input("\nCalibrate throttle? (y/n)", "y").lower() == "y":
        throt = test_throttle()
        if throt:
            config["car"].update({
                "throttle_channel": "P1",
                "throttle_neutral_pwm": throt["neutral"],
                "throttle_forward_max_pwm": throt["forward"],
                "throttle_reverse_max_pwm": throt["reverse"],
            })
            print(f"Throttle: neutral={throt['neutral']}, forward={throt['forward']}, reverse={throt['reverse']}")

    # Safety limits
    print("\n--- Safety Limits ---")
    max_steer = float(get_input("Max steering (0.0-1.0)", config["car"].get("max_steering", 0.65)))
    max_throt = float(get_input("Max throttle (0.0-1.0)", config["car"].get("max_throttle", 0.15)))
    config["car"]["max_steering"] = max_steer
    config["car"]["max_throttle"] = max_throt

    # Save to local config (overrides)
    if "car" in config:
        local_config["car"] = config["car"]
        save_config(LOCAL_CONFIG_PATH, local_config)

    print("\n" + "=" * 60)
    print("CALIBRATION COMPLETE")
    print("=" * 60)
    print(f"Values saved to {LOCAL_CONFIG_PATH}")
    print("\nTo verify, run:")
    print("  python -c \"from car.car_adapter import CarAdapter; c=CarAdapter(); print('OK')\"")
    print("\nTo test full range:")
    print("  python -c \"")
    print("from car.car_adapter import CarAdapter")
    print("c = CarAdapter()")
    print("c.set_controls(-1, 0); import time; time.sleep(1)")
    print("c.set_controls(1, 0); time.sleep(1)")
    print("c.set_controls(0, 0); time.sleep(1)")
    print("c.set_controls(0, 0.5); time.sleep(1)")
    print("c.set_controls(0, 0)")
    print("c.close()")
    print("\"")
    print("\nThen enable motors with: python -m driving.drive --enable-motors")


if __name__ == "__main__":
    main()