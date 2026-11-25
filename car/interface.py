from abc import ABC, abstractmethod

class CarInterface(ABC):
    """Normalized command interface. steering/throttle are in [-1, 1]."""

    @abstractmethod
    def set_controls(self, steering: float, throttle: float) -> None:
        ...

    @abstractmethod
    def stop(self) -> None:
        ...

    def close(self) -> None:
        self.stop()
