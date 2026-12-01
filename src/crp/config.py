"""Config loading, seeding and small shared helpers."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Load the YAML config. `CRP_CONFIG` env var overrides the default path."""
    path = Path(path or os.environ.get("CRP_CONFIG", DEFAULT_CONFIG))
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base = path.resolve().parent.parent
    # Resolve relative paths against the repo root (or the config's project root).
    cfg["paths"] = {k: str((base / v).resolve()) if not Path(v).is_absolute() else v
                    for k, v in cfg["paths"].items()}
    if uri := os.environ.get("MLFLOW_TRACKING_URI"):   # e.g. http://mlflow:5000 in docker-compose
        cfg["mlflow"]["tracking_uri"] = uri
    return cfg


def config_for(root: str | os.PathLike, base: dict | None = None) -> dict[str, Any]:
    """Copy of the config with every data/report path re-rooted under `root` (tests, CI)."""
    import copy
    cfg = copy.deepcopy(base or load_config())
    root = Path(root)
    for key in cfg["paths"]:
        cfg["paths"][key] = str(root / key)
    cfg["mlflow"]["tracking_uri"] = f"sqlite:///{(root / 'mlflow.db').as_posix()}"
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def p(cfg: dict, key: str, *parts: str) -> Path:
    """Path helper: p(cfg, 'reports', 'validation') -> Path, created if needed for dirs."""
    out = Path(cfg["paths"][key]).joinpath(*parts)
    return out


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def file_sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def write_json(obj: Any, path: Path) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
