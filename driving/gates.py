"""Throttle gates for the driving orchestrator.

Each driving capability is a gate: a small object with
``update(snapshot) -> (reason, throttle_cap)`` or ``None`` when it has no
opinion this frame. ``limit_throttle`` asks every gate and keeps the
lowest cap, so any gate can only ever *reduce* the lane model's throttle.
Gates are listed in increasing precedence: when two gates cap the
throttle equally, the later gate's reason is reported. Steering always
comes from the lane-following model.

To add a new capability (traffic lights, ...):
1. Add its perception output to PerceptionSnapshot.
2. Implement a gate class following the convention above.
3. Append the gate to the gates list in driving/drive_stop_aware.main(),
   after the existing gates if it should outrank them.
"""
import time


class PerceptionSnapshot:
    """Per-frame perception results handed to every gate."""

    def __init__(self, stop_probability=0.0, distance_cm=None):
        self.stop_probability = float(stop_probability)
        self.distance_cm = distance_cm


class StopSignGate:
    """Debounced stop-sign gating for throttle.

    States:
    - DRIVING: counting consecutive stop detections.
    - HOLDING: stopped at a sign; resumes after hold_seconds.
    - COOLDOWN: just resumed; ignores detections for cooldown_seconds.
    """

    DRIVING = "driving"
    HOLDING = "holding"
    COOLDOWN = "cooldown"

    def __init__(self, probability_threshold, debounce_frames, hold_seconds, cooldown_seconds):
        if probability_threshold < 0 or probability_threshold > 1:
            raise ValueError("probability_threshold must be between 0 and 1.")
        if debounce_frames < 1:
            raise ValueError("debounce_frames must be at least 1.")
        if hold_seconds < 0 or cooldown_seconds < 0:
            raise ValueError("hold_seconds and cooldown_seconds cannot be negative.")
        self.probability_threshold = float(probability_threshold)
        self.debounce_frames = int(debounce_frames)
        self.hold_seconds = float(hold_seconds)
        self.cooldown_seconds = float(cooldown_seconds)
        self.state = self.DRIVING
        self._detections = 0
        self._state_started = time.monotonic()

    def update(self, snapshot):
        """Return (reason, throttle_cap) to stop, or None when free to drive."""
        now = time.monotonic()
        detected = snapshot.stop_probability >= self.probability_threshold

        if self.state == self.HOLDING:
            if now - self._state_started >= self.hold_seconds:
                self._enter(self.COOLDOWN, now)
            else:
                return (f"stop sign ({self.state})", 0.0)

        if self.state == self.COOLDOWN:
            if now - self._state_started >= self.cooldown_seconds:
                self._enter(self.DRIVING, now)
            else:
                return None

        # DRIVING (or just transitioned into it above)
        if detected:
            self._detections += 1
        else:
            self._detections = 0
        if self._detections >= self.debounce_frames:
            self._enter(self.HOLDING, now)
            return (f"stop sign ({self.state})", 0.0)
        return None

    def _enter(self, state, now):
        self.state = state
        self._state_started = now
        self._detections = 0


class ObstacleGate:
    """Cap the throttle from the forward rangefinder distance.

    A missing reading (None) is never treated as an obstacle: the gate
    only restricts the throttle when the sensor reports a distance inside
    the stop or creep zone.
    """

    def __init__(self, stop_cm, slow_cm, creep_throttle=0.02):
        if not 0 < stop_cm < slow_cm:
            raise ValueError("stop_cm must be greater than 0 and less than slow_cm.")
        if creep_throttle < 0:
            raise ValueError("creep_throttle cannot be negative.")
        self.stop_cm = float(stop_cm)
        self.slow_cm = float(slow_cm)
        self.creep_throttle = float(creep_throttle)

    def update(self, snapshot):
        distance = snapshot.distance_cm
        if distance is None:
            return None
        if distance <= self.stop_cm:
            return (f"obstacle stop at {distance:.0f}cm", 0.0)
        if distance <= self.slow_cm:
            return (f"obstacle creep at {distance:.0f}cm", self.creep_throttle)
        return None


def limit_throttle(lane_throttle, gates, snapshot):
    """Apply every gate; the lowest throttle cap wins.

    Returns (final_throttle, reason). reason is the printable explanation
    from the gate with the lowest cap (the later gate wins ties), or None
    when no gate offered a decision. Gates can only lower the throttle;
    caps above the lane model's proposal are ignored.
    """
    final_throttle = lane_throttle
    reason = None
    for gate in gates:
        decision = gate.update(snapshot)
        if decision is None:
            continue
        decision_reason, cap = decision
        if cap <= final_throttle:
            final_throttle = cap
            reason = decision_reason
    return final_throttle, reason
