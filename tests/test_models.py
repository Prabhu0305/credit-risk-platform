import copy

import numpy as np
import pandas as pd
import pytest

from crp.models.metrics import (
    all_metrics,
    approval_threshold,
    expected_calibration_error,
    ks_statistic,
    recall_at_approval,
)
from crp.models.transformers import CategoryAligner, Winsorizer


def test_ks_perfect_and_random():
    y = np.array([0, 0, 0, 1, 1, 1])
    assert ks_statistic(y, np.array([.1, .2, .3, .7, .8, .9])) == pytest.approx(1.0)
    assert ks_statistic(y, np.full(6, 0.5)) == pytest.approx(0.0)


def test_recall_at_fixed_approval_rate():
    # 10 applicants, approve the 8 lowest-risk; the 2 declined contain 2 of the 3 bads
    y = np.array([0, 0, 0, 0, 0, 0, 1, 0, 1, 1])
    p = np.arange(10) / 10
    r = recall_at_approval(y, p, approval_rate=0.8)
    assert r["approval_rate_actual"] == pytest.approx(0.8)
    assert r["recall_bads_declined"] == pytest.approx(2 / 3)
    assert r["bad_rate_approved"] == pytest.approx(1 / 8)
    assert approval_threshold(p, 0.8) == pytest.approx(np.quantile(p, 0.8))


def test_ece_zero_when_calibrated():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 200_000)
    y = (rng.uniform(0, 1, p.size) < p).astype(int)
    assert expected_calibration_error(y, p) < 0.01
    assert expected_calibration_error(y, np.clip(p * 0.5, 0, 1)) > 0.2


def test_all_metrics_keys():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    m = all_metrics(y, rng.uniform(size=500), 0.8)
    assert {"roc_auc", "pr_auc", "ks", "recall_at_approval", "brier", "ece", "gini"} <= m.keys()


def test_category_aligner_maps_unseen_levels_to_nan():
    train = pd.DataFrame({"c": pd.Categorical(["a", "b", "a"]), "x": [1, 2, 3]})
    al = CategoryAligner(["c"]).fit(train)
    out = al.transform(pd.DataFrame({"c": ["b", "zzz"], "x": ["4", None]}))
    assert list(out["c"].cat.categories) == ["a", "b"]
    assert out["c"].isna().tolist() == [False, True]
    assert out["x"].dtype == float and np.isnan(out["x"].iloc[1])


def test_winsorizer_clips_to_training_quantiles():
    w = Winsorizer(0.1, 0.9).fit(np.arange(100, dtype=float).reshape(-1, 1))
    out = w.transform(np.array([[-1000.0], [50.0], [1e9]]))
    assert out[0, 0] == pytest.approx(9.9) and out[1, 0] == 50 and out[2, 0] == pytest.approx(89.1)


def test_train_register_and_reload_champion(synth_cfg):
    from crp.features.build import build_features
    from crp.models.train import load_champion, model_features, prepare_X, train_all

    cfg = copy.deepcopy(synth_cfg)
    cfg["model"]["lightgbm"].update(n_estimators=60, early_stopping_rounds=20)
    build_features(cfg, force=True)
    res = train_all(cfg)
    assert res["champion"] in ("logreg", "lightgbm")
    assert res["registered_version"] >= 1
    for m in ("logreg", "lightgbm"):
        assert 0.5 < res[m]["val"]["roc_auc"] <= 1.0          # synthetic data has real signal
    pipe, uri = load_champion(cfg)
    feats, cats, _ = model_features(cfg)
    row = pd.DataFrame([{"ext_source_3": 0.5, "contract_type": "Cash loans"}])
    pd_ = pipe.predict_proba(prepare_X(row, feats, cats))[:, 1]   # sparse payload still scores
    assert 0 <= pd_[0] <= 1 and uri.endswith("@champion")


def test_identical_retrain_is_registered_but_not_promoted(synth_cfg):
    from crp.models.train import train_all

    cfg = copy.deepcopy(synth_cfg)
    cfg["model"]["lightgbm"].update(n_estimators=60, early_stopping_rounds=20)
    first = train_all(cfg)
    second = train_all(cfg)                     # same data + seed -> same val AUC -> no promotion
    assert second["registered_version"] == first["registered_version"] + 1
    assert second["promoted"] is False
    assert second["champion_version"] == first["champion_version"]
