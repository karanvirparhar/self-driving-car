#!/usr/bin/env python3
"""Test gamepad controls with calibrated hardware.

Run AFTER PWM calibration (tools/calibrate_pwm.py).
This verifies gamepad -> normalized -> PWM -> hardware works correctly.

Usage:
    python -m tools.test_gamepad              # Test input only (no hardware)
    python -m tools.test_gamepad --hardware   # Test with actual servos/motors (wheels lifted!)
    python -m tools.test_gamepad --debug      # Print raw values for debugging
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pygame
from recording.controller import GamepadController, create_controller
from config import load_config


def test_gamepad_input(controller):
    """Test gamepad raw input without hardware."""
    print("=" * 60)
    print("GAMEPAD INPUT TEST (no hardware)")
    print("=" * 60)
    print("Move sticks/triggers/buttons. Press Start to quit.\n")

    try:
        while True:
            state = controller.get_state()
            
            # Display current state
            print(f"\rSteering: {state.steering:+.2f}  "
                  f"Throttle: {state.throttle:+.2f}  "
                  f"Emergency: {'YES' if state.emergency_stop else 'no'}  "
                  f"Quit: {'YES' if state.quit else 'no'}    ", end="")
            
            if state.quit:
                print("\nQuit requested.")
                break
                
            pygame.time.wait(50)  # 20Hz polling
            
    except KeyboardInterrupt:
        print("\nInterrupted.")


def test_gamepad_with_hardware(controller):
    """Test gamepad controlling PiRacer steering and DC motors."""
    from car.car_adapter import CarAdapter
    import time

    print("=" * 60)
    print("GAMEPAD + HARDWARE TEST (WHEELS MUST BE LIFTED!)")
    print("=" * 60)
    print("Configured steering/throttle axes control the car.")
    print("Configured emergency-stop button stops the motors; quit button exits.")
    print("WHEELS MUST BE LIFTED OFF GROUND!")
    print()

    confirm = input("Wheels lifted? Type 'yes' to continue: ").strip().lower()
    if confirm != "yes":
        print("Aborted.")
        return

    car = CarAdapter()
    car_cfg = load_config().car
    print("Hardware initialized. Starting test...")
    print("Move gamepad controls to see values. Press Start to quit.\n")

    try:
        while True:
            state = controller.get_state()
            
            # Check for quit BEFORE processing
            if state.quit:
                print("\nQuit requested.")
                break
            
            raw_steering = state.steering
            raw_throttle = state.throttle
            steering = raw_steering
            throttle = max(-car_cfg.max_throttle, min(car_cfg.max_throttle, raw_throttle))

            # Emergency stop
            if state.emergency_stop:
                throttle = 0.0

            # Get PWM values that will be sent to hardware
            steer_pwm = map_steering(steering, car_cfg)
            motor_duty = round(abs(throttle) * 4095)

            # Display debug info
            print(f"\rRaw: steer={raw_steering:+.2f} thr={raw_throttle:+.2f} | "
                  f"Scaled: steer={steering:+.3f} thr={throttle:+.3f} | "
                  f"PWM counts: steer={steer_pwm} motor-duty={motor_duty} | "
                  f"Emerg: {'YES' if state.emergency_stop else 'no'}    ", end="")

            # Send to hardware
            car.set_controls(steering, throttle)

            time.sleep(0.05)  # 20Hz

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        car.stop()
        car.close()
        print("\nHardware stopped.")


def map_steering(steering, car_cfg):
    """Map normalized steering to a PCA9685 count."""
    steering = max(-car_cfg.max_steering, min(car_cfg.max_steering, steering))
    position = steering / car_cfg.max_steering
    if position >= 0:
        pwm = int(car_cfg.steering_center_pwm +
                  position * (car_cfg.steering_right_pwm - car_cfg.steering_center_pwm))
    else:
        pwm = int(car_cfg.steering_center_pwm +
                  position * (car_cfg.steering_center_pwm - car_cfg.steering_left_pwm))
    return max(
        min(car_cfg.steering_left_pwm, car_cfg.steering_right_pwm),
        min(max(car_cfg.steering_left_pwm, car_cfg.steering_right_pwm), pwm),
    )

def show_mapping():
    """Display current gamepad mapping."""
    gamepad = load_config().gamepad
    print("=" * 60)
    print("CONFIGURED GAMEPAD MAPPING")
    print("=" * 60)
    print(f"""
AXES:
  Steering (axis {gamepad.steering_axis}) -> {'inverted ' if gamepad.steering_invert else ''}steering
  Throttle (axis {gamepad.throttle_axis}) -> {'inverted ' if gamepad.throttle_invert else ''}forward/reverse
  Deadzone: {gamepad.deadzone}

BUTTONS:
  Button {gamepad.emergency_stop_button} -> Emergency stop (throttle = 0)
  Button {gamepad.quit_button} -> Quit recording/test

The configured device index is {gamepad.device_index}.
Hardware output is limited by the car's max_steering and max_throttle settings.
""")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Test gamepad controls")
    parser.add_argument("--hardware", action="store_true",
                        help="Test with actual servos/motors (wheels lifted!)")
    parser.add_argument("--no-gamepad", action="store_true",
                        help="Force keyboard fallback")
    parser.add_argument("--debug", action="store_true",
                        help="Print raw and calculated PWM values")
    args = parser.parse_args()

    show_mapping()

    print("Initializing gamepad...")
    try:
        controller = create_controller(prefer_gamepad=not args.no_gamepad)
    except RuntimeError as e:
        print(f"Error: {e}")
        return

    if args.hardware:
        test_gamepad_with_hardware(controller)
    else:
        test_gamepad_input(controller)

    controller.close()
    print("\nDone.")


if __name__ == "__main__":
    main()