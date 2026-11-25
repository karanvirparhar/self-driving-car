"""Configuration loader - simple namespace objects."""
import yaml


class _Namespace:
    """Simple object for attribute access: cfg.camera.width"""
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            if isinstance(v, dict):
                setattr(self, k, _Namespace(**v))
            else:
                setattr(self, k, v)
    
    def __repr__(self):
        attrs = ", ".join(f"{k}={v!r}" for k, v in self.__dict__.items())
        return f"Namespace({attrs})"


def load_config(path: str = "config.yaml") -> _Namespace:
    """Load config.yaml and return nested namespace for attribute access."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    return _Namespace(**raw)


# Global instance for convenience
CONFIG = load_config()