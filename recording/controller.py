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
    
    Default mapping (Xbox-style):
    - Left stick X: steering
    - Right trigger: forward throttle
    - Left trigger: reverse throttle
    - A button: emergency stop (throttle=0)
    - Start button: quit
    """
    
    def __init__(self, deadzone: float = 0.1):
        pygame.init()
        pygame.joystick.init()
        
        self.deadzone = deadzone
        self.joystick: Optional[pygame.joystick.Joystick] = None
        self._init_joystick()
    
    def _init_joystick(self):
        count = pygame.joystick.get_count()
        if count == 0:
            raise RuntimeError("No gamepad detected. Connect a gamepad to record.")
        
        self.joystick = pygame.joystick.Joystick(0)
        self.joystick.init()
        print(f"Gamepad: {self.joystick.get_name()} ({self.joystick.get_numaxes()} axes, {self.joystick.get_numbuttons()} buttons)")
    
    def get_state(self) -> GamepadState:
        """Poll gamepad and return current state."""
        pygame.event.pump()  # Update joystick state
        
        # Left stick X-axis for steering (typically axis 0)
        raw_steer = 0.0
        if self.joystick.get_numaxes() > 0:
            raw_steer = self.joystick.get_axis(0)
        steering = self._apply_deadzone(raw_steer)
        
        # Triggers for throttle (typically axis 5=right, axis 2=left)
        # Normalize from [-1,1] to [0,1] where -1=released, 1=pressed
        forward = 0.0
        reverse = 0.0
        
        if self.joystick.get_numaxes() > 5:
            # Right trigger (forward)
            raw = self.joystick.get_axis(5)
            forward = max(0.0, (raw + 1.0) / 2.0)
        
        if self.joystick.get_numaxes() > 2:
            # Left trigger (reverse)
            raw = self.joystick.get_axis(2)
            reverse = max(0.0, (raw + 1.0) / 2.0)
        
        throttle = forward - reverse
        
        # Buttons
        emergency_stop = False
        quit_requested = False
        
        if self.joystick.get_numbuttons() > 0 and self.joystick.get_button(0):
            emergency_stop = True
            throttle = 0.0
        
        if self.joystick.get_numbuttons() > 7 and self.joystick.get_button(7):
            quit_requested = True
        
        return GamepadState(
            steering=steering,
            throttle=throttle,
            quit=quit_requested,
            emergency_stop=emergency_stop
        )
    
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


def create_controller():
    """Create gamepad controller. Raises RuntimeError if no gamepad found."""
    return GamepadController()