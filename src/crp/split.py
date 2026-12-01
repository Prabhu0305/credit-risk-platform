"""Group-aware, deterministic train/val/test split.

Home Credit has no absolute timestamps (all DAYS_* are relative to each applicant's own
application date), so a true out-of-time split is impossible. Instead each applicant is
assigned by a salted hash of SK_ID_CURR:
  * group-aware - an applicant and all of their history rows land in exactly one split;
  * deterministic - no RNG state, same assignment on every machine and every rerun;
  * stable - adding new applicants never moves existing ones between splits.
Kaggle's application_test (no labels) is kept out entirely and used as a 'later batch' for
drift monitoring.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

SALT = "crp-split-v1"


def hash_unit(ids: pd.Series, salt: str = SALT) -> np.ndarray:
    """Map each id to a uniform number in [0, 1) via sha256 (first 8 bytes)."""
    return np.array([int.from_bytes(hashlib.sha256(f"{salt}:{i}".encode()).digest()[:8], "big") / 2**64
                     for i in ids])


def assign_split(df: pd.DataFrame, cfg: dict) -> pd.Series:
    sc = cfg["split"]
    u = hash_unit(df[sc["group_key"]])
    test_cut, val_cut = sc["test_frac"], sc["test_frac"] + sc["val_frac"]
    return pd.Series(np.where(u < test_cut, "test", np.where(u < val_cut, "val", "train")),
                     index=df.index, name="split")


def labelled_splits(features: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    lab = features[features["dataset"] == "train"].copy()
    lab["split"] = assign_split(lab, cfg)
    return {s: lab[lab["split"] == s].drop(columns="split") for s in ("train", "val", "test")}


def split_summary(splits: dict[str, pd.DataFrame], target: str = "TARGET") -> dict:
    ids = {k: set(v["SK_ID_CURR"]) for k, v in splits.items()}
    return {
        "sizes": {k: len(v) for k, v in splits.items()},
        "default_rate": {k: round(float(v[target].mean()), 5) for k, v in splits.items()},
        "id_overlap": {f"{a}&{b}": len(ids[a] & ids[b])
                       for a, b in [("train", "val"), ("train", "test"), ("val", "test")]},
    }
