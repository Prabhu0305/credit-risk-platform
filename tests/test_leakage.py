import copy

import numpy as np
import pandas as pd
import pytest

from crp.features.build import build_features, compute_features, load_features
from crp.features.registry import feature_names
from crp.leakage import LeakageError, point_in_time_check, run_leakage_checks, single_feature_strength
from crp.split import assign_split, labelled_splits, split_summary


@pytest.fixture(scope="module")
def built_cfg(synth_cfg):
    cfg = copy.deepcopy(synth_cfg)
    cfg["leakage"]["max_single_feature_auc"] = 0.99   # synthetic drivers are deliberately strong
    cfg["leakage"]["max_abs_target_corr"] = 0.99
    build_features(cfg, force=True)
    return cfg


def test_canary_target_leak_is_flagged():
    rng = np.random.default_rng(0)
    y = pd.Series(rng.integers(0, 2, 2000))
    df = pd.DataFrame({"honest": rng.normal(size=2000),
                       "canary_leak": y + rng.normal(0, 0.1, 2000)})
    s = single_feature_strength(df, y, ["honest", "canary_leak"])
    assert s.loc["canary_leak", "auc"] > 0.95
    assert s.loc["honest", "auc"] < 0.6


def test_pipeline_passes_on_clean_features(built_cfg):
    assert run_leakage_checks(built_cfg)["passed"]


def test_point_in_time_violation_detected_when_features_tampered(built_cfg):
    built = load_features(built_cfg)
    tampered = built.copy()
    tampered.loc[tampered.index[:5], "inst_late_rate"] = 0.987   # pretend a cutoff was removed
    res = point_in_time_check(built_cfg, tampered, feature_names())
    assert res["inst_late_rate"]["built_vs_pit_rebuild_diff"] == 5
    assert res["amt_credit"]["built_vs_pit_rebuild_diff"] == 0


def test_unreviewed_flag_fails_pipeline(built_cfg):
    cfg = copy.deepcopy(built_cfg)
    cfg["leakage"]["max_single_feature_auc"] = 0.5001     # everything with signal gets flagged
    cfg["leakage"]["reviewed_allowlist"] = {}
    with pytest.raises(LeakageError):
        run_leakage_checks(cfg)


def test_hash_split_is_deterministic_disjoint_and_stable(synth_cfg):
    df = compute_features(synth_cfg)
    s1 = labelled_splits(df, synth_cfg)
    s2 = labelled_splits(df, synth_cfg)
    assert all(s1[k].SK_ID_CURR.equals(s2[k].SK_ID_CURR) for k in s1)
    assert sum(split_summary(s1)["id_overlap"].values()) == 0
    # adding new applicants never moves existing ones
    lab = df[df.dataset == "train"]
    before = assign_split(lab, synth_cfg)
    extra = lab.head(50).assign(SK_ID_CURR=lab.SK_ID_CURR.head(50) + 10_000_000)
    after = assign_split(pd.concat([lab, extra], ignore_index=True), synth_cfg)
    assert (after.iloc[: len(lab)].to_numpy() == before.to_numpy()).all()
    sizes = split_summary(s1)["sizes"]
    assert sizes["train"] > sizes["val"] > 0 and sizes["test"] > 0
