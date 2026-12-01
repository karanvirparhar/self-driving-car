"""Gamepad controller for recording sessions."""
import pygame
from typing import Optional, NamedTuple


class GamepadState(NamedTuple):
    steering: float = 0.0      # -1.0 to 1.0
    throttle: float = 0.0      # -1.0 to 1.0
    quit: bool = False
    emergency_stop: bool = False


class GamepadController:
    """
    Handles gamepad input for driving.
    Supports standard USB gamepads (Xbox, Logitech, generic).
    
    Default mapping follows the reference gamepad:
    - Left stick X (axis 0): steering
    - Right stick Y (axis 4): forward/reverse throttle
    - A button: emergency stop (throttle=0)
    - Start button: quit
    """
    
    def __init__(self, deadzone=None):
        pygame.init()
        pygame.joystick.init()

        from config import load_config
        gamepad_cfg = load_config().gamepad
        self.deadzone = float(gamepad_cfg.deadzone if deadzone is None else deadzone)
        self.steering_axis = int(gamepad_cfg.steering_axis)
        self.throttle_axis = int(gamepad_cfg.throttle_axis)
        self.steering_invert = bool(gamepad_cfg.steering_invert)
        self.throttle_invert = bool(gamepad_cfg.throttle_invert)
        self.emergency_stop_button = int(gamepad_cfg.emergency_stop_button)
        self.quit_button = int(gamepad_cfg.quit_button)
        self.device_index = int(gamepad_cfg.device_index)
        if not 0.0 <= self.deadzone < 1.0:
            raise ValueError("gamepad.deadzone must be at least 0 and less than 1.")
        if min(
            self.steering_axis, self.throttle_axis,
            self.emergency_stop_button, self.quit_button, self.device_index,
        ) < 0:
            raise ValueError("Gamepad axes, buttons, and device index cannot be negative.")
        self.joystick: Optional[pygame.joystick.Joystick] = None
        self._init_joystick()
    
    def _init_joystick(self):
        count = pygame.joystick.get_count()
        if count == 0:
            raise RuntimeError("No gamepad detected. Connect a gamepad to record.")
        
        if not 0 <= self.device_index < count:
            raise RuntimeError(
                f"Configured gamepad index {self.device_index} is unavailable; "
                f"{count} device(s) detected."
            )
        self.joystick = pygame.joystick.Joystick(self.device_index)
        self.joystick.init()
        print(f"Gamepad: {self.joystick.get_name()} ({self.joystick.get_numaxes()} axes, {self.joystick.get_numbuttons()} buttons)")
    
    def get_state(self) -> GamepadState:
        """Poll gamepad and return current state."""
        pygame.event.pump()  # Update joystick state
        
        raw_steer = self._read_axis(self.steering_axis)
        if self.steering_invert:
            raw_steer = -raw_steer
        steering = self._apply_deadzone(raw_steer)
        raw_throttle = self._read_axis(self.throttle_axis)
        if self.throttle_invert:
            raw_throttle = -raw_throttle
        throttle = self._apply_deadzone(raw_throttle)

        # Buttons
        emergency_stop = (
            self.emergency_stop_button < self.joystick.get_numbuttons()
            and bool(self.joystick.get_button(self.emergency_stop_button))
        )
        quit_requested = (
            self.quit_button < self.joystick.get_numbuttons()
            and bool(self.joystick.get_button(self.quit_button))
        )
        if emergency_stop:
            throttle = 0.0
        
        return GamepadState(
            steering=steering,
            throttle=throttle,
            quit=quit_requested,
            emergency_stop=emergency_stop
        )

    def _read_axis(self, axis: int) -> float:
        if axis < 0 or axis >= self.joystick.get_numaxes():
            return 0.0
        return float(self.joystick.get_axis(axis))
    
    def _apply_deadzone(self, value: float) -> float:
        """Apply deadzone and normalize."""
        if abs(value) < self.deadzone:
            return 0.0
        # Rescale to use full range outside deadzone
        sign = 1.0 if value > 0 else -1.0
        return sign * (abs(value) - self.deadzone) / (1.0 - self.deadzone)
    
    def close(self):
        if self.joystick:
            self.joystick.quit()
        pygame.joystick.quit()


class KeyboardController:
    """Fallback keyboard controller."""

    def __init__(self):
        pygame.init()

    def get_state(self) -> GamepadState:
        keys = pygame.key.get_pressed()

        quit_requested = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                quit_requested = True
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_q:
                quit_requested = True

        # Steering
        steer_left = keys[pygame.K_LEFT] or keys[pygame.K_a]
        steer_right = keys[pygame.K_RIGHT] or keys[pygame.K_d]
        steering = float(steer_right) - float(steer_left)

        # Throttle
        throttle_up = keys[pygame.K_UP] or keys[pygame.K_w]
        throttle_down = keys[pygame.K_DOWN] or keys[pygame.K_s]
        throttle = float(throttle_up) - float(throttle_down)

        # Space = emergency stop
        emergency_stop = keys[pygame.K_SPACE]
        if emergency_stop:
            throttle = 0.0

        return GamepadState(
            steering=steering,
            throttle=throttle,
            quit=quit_requested,
            emergency_stop=emergency_stop
        )

    def close(self):
        pygame.quit()


def create_controller(prefer_gamepad: bool = True):
    """Create best available controller.

    Args:
        prefer_gamepad: If True, try gamepad first, fall back to keyboard.
                       If False, use keyboard directly.
    """
    if prefer_gamepad:
        try:
            return GamepadController()
        except RuntimeError as e:
            print(f"Gamepad not available: {e}. Falling back to keyboard.")
            return KeyboardController()
    return KeyboardController()