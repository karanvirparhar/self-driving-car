#!/usr/bin/env python3
"""Test gamepad controls with calibrated hardware.

Run AFTER PWM calibration (tools/calibrate_pwm.py).
This verifies gamepad -> normalized -> PWM -> hardware works correctly.

Usage:
    python -m tools.test_gamepad              # Test input only (no hardware)
    python -m tools.test_gamepad --hardware   # Test with actual servos/motors (wheels lifted!)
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
    """Test gamepad controlling actual servos/motors."""
    from car.car_adapter import CarAdapter
    import time

    print("=" * 60)
    print("GAMEPAD + HARDWARE TEST (WHEELS MUST BE LIFTED!)")
    print("=" * 60)
    print("Left stick X = steering, Triggers = throttle")
    print("A = emergency stop, Start = quit")
    print("WHEELS MUST BE LIFTED OFF GROUND!")
    print()

    confirm = input("Wheels lifted? Type 'yes' to continue: ").strip().lower()
    if confirm != "yes":
        print("Aborted.")
        return

    car = CarAdapter()
    print("Hardware initialized. Starting test...")
    print("Press Start button to quit.\n")

    try:
        while True:
            state = controller.get_state()
            
            if state.quit:
                print("\nQuit requested.")
                break
            
            # Apply config scaling (same as recording)
            cfg = load_config()
            rec = cfg.recording
            steering = state.steering * rec.steering_step
            throttle = state.throttle * rec.throttle_step
            throttle = max(-rec.max_throttle, min(rec.max_throttle, throttle))
            
            # Emergency stop
            if state.emergency_stop:
                throttle = 0.0
            
            # Send to hardware
            car.set_controls(steering, throttle)
            
            # Display
            print(f"\rSteering: {steering:+.3f}  Throttle: {throttle:+.3f}  "
                  f"Emergency: {'YES' if state.emergency_stop else 'no'}    ", end="")
            
            time.sleep(0.05)  # 20Hz
            
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        car.stop()
        car.close()
        print("\nHardware stopped.")


def show_mapping():
    """Display current gamepad mapping."""
    print("=" * 60)
    print("GAMEPAD MAPPING (Xbox-style)")
    print("=" * 60)
    print("""
AXES:
  Left Stick X (axis 0)     -> Steering (-1.0 left to +1.0 right)
  Left Trigger (axis 2)     -> Reverse throttle (0.0 to -1.0)
  Right Trigger (axis 5)    -> Forward throttle (0.0 to +1.0)

BUTTONS:
  A (button 0)              -> Emergency stop (throttle = 0)
  Start (button 7)          -> Quit recording/test

SCALING (from config.recording):
  steering_step = 0.08      # Keyboard step per frame
  throttle_step = 0.03      # Keyboard step per frame
  max_throttle = 0.15       # Hard limit

NOTE: Gamepad uses FULL -1.0 to +1.0 range, scaled by config.
      Keyboard uses step increments.
""")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Test gamepad controls")
    parser.add_argument("--hardware", action="store_true",
                        help="Test with actual servos/motors (wheels lifted!)")
    parser.add_argument("--no-gamepad", action="store_true",
                        help="Force keyboard fallback")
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