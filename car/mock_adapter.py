from .interface import CarInterface

class MockCar(CarInterface):
    """Safe adapter: prints commands and never moves hardware."""
    def set_controls(self, steering: float, throttle: float) -> None:
        print(f"[MOCK] steering={steering:+.3f} throttle={throttle:+.3f}")

    def stop(self) -> None:
        print("[MOCK] STOP")
