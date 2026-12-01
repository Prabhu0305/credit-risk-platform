"""Feature registry (configs/feature_registry.yaml): the single source of truth for what each
feature means, where it comes from, who owns it and since which version it exists."""
from __future__ import annotations

import pandas as pd
import yaml

from crp.config import ROOT

REGISTRY_PATH = ROOT / "configs" / "feature_registry.yaml"
REQUIRED = {"name", "definition", "source_tables", "owner", "version", "dtype", "group"}
META_COLUMNS = {"SK_ID_CURR", "TARGET", "dataset"}


class RegistryError(ValueError):
    pass


def load_registry(path=REGISTRY_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        reg = yaml.safe_load(f)
    names = [f["name"] for f in reg["features"]]
    if len(names) != len(set(names)):
        raise RegistryError("duplicate feature names in registry")
    for f in reg["features"]:
        if missing := REQUIRED - f.keys():
            raise RegistryError(f"{f.get('name')}: missing fields {sorted(missing)}")
    return reg


def feature_names(reg: dict | None = None, dtype: str | None = None) -> list[str]:
    reg = reg or load_registry()
    return [f["name"] for f in reg["features"] if dtype is None or f["dtype"] == dtype]


def check_against_registry(df: pd.DataFrame, reg: dict) -> None:
    built = set(df.columns) - META_COLUMNS
    declared = set(feature_names(reg))
    if undocumented := built - declared:
        raise RegistryError(f"features built but not in registry: {sorted(undocumented)}")
    if unbuilt := declared - built:
        raise RegistryError(f"registry features not built: {sorted(unbuilt)}")
    for f in reg["features"]:
        is_cat = isinstance(df[f["name"]].dtype, pd.CategoricalDtype)
        if (f["dtype"] == "categorical") != is_cat:
            raise RegistryError(f"{f['name']}: registry dtype {f['dtype']} but built {df[f['name']].dtype}")
