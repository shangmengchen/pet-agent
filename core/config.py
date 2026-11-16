from pathlib import Path

import yaml


def load_config(path: str) -> dict:
    with open(Path(path), encoding="utf-8") as f:
        return yaml.safe_load(f)
