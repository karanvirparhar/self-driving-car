#!/usr/bin/env python3
"""Interactive PWM calibration for steering and throttle (robot-hat v3+)."""
import sys
from pathlib import Path
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from robot_hat import PCA9685
except ImportError:
    print("ERROR: robot-hat not installed. Run: pip install robot-hat")
    sys.exit(1)


CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"
LOCAL_CONFIG_PATH = Path(__file__).parent.parent / "config.local.yaml"


def load_config(path):
    if path.exists():
        with open(path) as f:
            return yaml.safe_load(f) or {}
    return {}


def get_input(prompt, default=None):
    if default is not None:
        prompt = f"{prompt} [{default}]: "
    else:
        prompt = f"{prompt}: "
    val = input(prompt).strip()
    return val if val else default


def test_channel(pca, channel, name, default_us=1500):
    """Interactive test for a PWM channel."""
    print(f"\n--- {name} (Channel {channel}) ---")
    pwm_us = default_us
    while True:
        # Convert microseconds to duty cycle (0-65535)
        # 50Hz = 20ms period = 20000 microseconds
        duty = int(pwm_us / 20000 * 65535)
        duty = max(0, min(65535, duty))
        
        # Use pca.set_pwm(channel, 0, duty) or pca.channels[channel].duty_cycle
        # Try different API approaches
        try:
            pca.set_pwm(channel, 0, duty)
        except AttributeError:
            try:
                pca.channels[channel].duty_cycle = duty
            except AttributeError:
                print("ERROR: Cannot find PWM channel API")
                return None
        
        print(f"Pulse: {pwm_us}µs (duty: {duty}) - OK? (y/n/q)")
        resp = input().strip().lower()
        if resp == "y":
            return pwm_us
        elif resp == "q":
            return None
        try:
            pwm_us = int(resp)
        except ValueError:
            print("Enter a number or 'y'/'q'")


def main():
    pca = PCA9685(address=0x40)
    pca.frequency = 50
    
    print("PWM Calibration Tool (robot-hat v3+)")
    print("=" * 50)
    print("Wheels MUST be lifted!")
    
    config = load_config(Path(__file__).parent.parent / "config.yaml")
    if "car" not in config:
        config["car"] = {}
    car = config["car"]
    
    # Steering (channel 0)
    if input("\nCalibrate steering (ch 0)? (y/n) ").lower() == "y":
        center = test_channel(pca, 0, "STEERING CENTER", car.get("steering_center_pwm", 1500))
        if center is None: return
        left = test_channel(pca, 0, "STEERING LEFT", car.get("steering_left_pwm", 1100))
        if left is None: return
        right = test_channel(pca, 0, "STEERING RIGHT", car.get("steering_right_pwm", 1900))
        if right is None: return
        car.update({
            "steering_channel": 0,
            "steering_center_pwm": center,
            "steering_left_pwm": left,
            "steering_right_pwm": right,
        })
    
    # Throttle (channel 1)
    if input("\nCalibrate throttle (ch 1)? (y/n) ").lower() == "y":
        neutral = test_channel(pca, 1, "THROTTLE NEUTRAL", car.get("throttle_neutral_pwm", 1500))
        if neutral is None: return
        forward = test_channel(pca, 1, "THROTTLE FORWARD MAX", car.get("throttle_forward_max_pwm", 1700))
        if forward is None: return
        reverse = test_channel(pca, 1, "THROTTLE REVERSE MAX", car.get("throttle_reverse_max_pwm", 1300))
        if reverse is None: return
        car.update({
            "throttle_channel": 1,
            "throttle_neutral_pwm": neutral,
            "throttle_forward_max_pwm": forward,
            "throttle_reverse_max_pwm": reverse,
        })
    
    car["max_steering"] = float(input(f"Max steering (0.0-1.0) [{car.get('max_steering', 0.65)}]: ") or car.get("max_steering", 0.65))
    car["max_throttle"] = float(input(f"Max throttle (0.0-1.0) [{car.get('max_throttle', 0.15)}]: ") or car.get("max_throttle", 0.15))
    
    local_config = load_config(Path(__file__).parent.parent / "config.local.yaml")
    local_config["car"] = car
    with open(Path(__file__).parent.parent / "config.local.yaml", "w") as f:
        yaml.dump(local_config, f, default_flow_style=False, sort_keys=False)
    print(f"\nSaved to config.local.yaml")


if __name__ == "__main__":
    main()