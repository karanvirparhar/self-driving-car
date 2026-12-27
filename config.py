"""Configuration loader - simple namespace objects with local override support."""
import yaml
from pathlib import Path


# Hard safety ceiling for throttle anywhere in the project: CLI values,
# config values, and hardware output are all validated against this.
# Raise it only deliberately, after testing shows the car is trustworthy
# at higher speeds; every throttle path imports this constant.
MAX_THROTTLE_CEILING = 0.5
MAX_STEERING_CEILING = 1.0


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


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base."""
    result = base.copy()
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def load_config(path: str = "config.yaml") -> _Namespace:
    """Load config.yaml and optional config.local.yaml, merge them, return namespace.
    
    config.local.yaml overrides config.yaml (for per-car calibration).
    """
    base_path = Path(path)
    local_path = base_path.with_name("config.local.yaml")
    
    # Load base config
    with open(base_path) as f:
        base = yaml.safe_load(f) or {}
    
    # Load and merge local config if exists
    if local_path.exists():
        with open(local_path) as f:
            local = yaml.safe_load(f) or {}
        base = _deep_merge(base, local)
    
    return _Namespace(**base)


# Global instance for convenience
CONFIG = load_config()