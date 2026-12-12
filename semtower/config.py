from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = ROOT / "configs" / "base.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(cfg: dict, key: str) -> Path:
    """Resolve a `paths:` entry relative to the repo root."""
    return ROOT / cfg["paths"][key]
