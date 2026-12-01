import numpy as np
import pandas as pd
import pytest

from crp.config import load_config
from crp.monitoring.drift import compare, psi, simulate_shift


def test_psi_zero_for_identical_and_large_for_shifted():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(size=20_000))
    assert psi(a, a) == pytest.approx(0, abs=1e-9)
    assert psi(a, pd.Series(rng.normal(size=20_000))) < 0.01
    assert psi(a, pd.Series(rng.normal(1.0, 1, 20_000))) > 0.25


def test_psi_counts_missingness_and_categories():
    ref = pd.Series(np.r_[np.arange(900.0), [np.nan] * 100])
    cur = pd.Series(np.r_[np.arange(600.0), [np.nan] * 400])
    assert psi(ref, cur) > 0.25
    c1 = pd.Series(pd.Categorical(["a"] * 90 + ["b"] * 10))
    c2 = pd.Series(pd.Categorical(["a"] * 50 + ["b"] * 50))
    assert psi(c1, c2) > 0.25 and psi(c1, c1) == pytest.approx(0, abs=1e-9)


def _frame(n, seed):
    rng = np.random.default_rng(seed)
    e = rng.uniform(0, 1, (n, 3))
    inc = rng.lognormal(12, 0.4, n)
    cred = inc * rng.uniform(1, 5, n)
    return pd.DataFrame({
        "amt_income_total": inc, "amt_credit": cred, "credit_income_ratio": cred / inc,
        "annuity_income_ratio": cred / 20 / inc, "income_per_family_member": inc / 2,
        "bureau_debt_income_ratio": rng.uniform(0, 3, n), "ext_source_1": e[:, 0], "ext_source_2": e[:, 1],
        "ext_source_3": e[:, 2], "ext_source_mean": e.mean(1), "ext_source_min": e.min(1),
        "bureau_enquiries_year": rng.integers(0, 5, n).astype(float),
        "contract_type": pd.Categorical(rng.choice(["Cash loans", "Revolving loans"], n, p=[.9, .1])),
        "prediction": rng.uniform(0, 0.3, n)})


def test_simulated_shift_keeps_derived_features_consistent():
    d = _frame(5000, 1)
    s = simulate_shift(d, seed=0)
    assert np.allclose(s.credit_income_ratio, s.amt_credit / s.amt_income_total)
    assert s.ext_source_3.isna().mean() > 0.2
    assert (s.contract_type == "Revolving loans").mean() > (d.contract_type == "Revolving loans").mean()
    m = s[["ext_source_1", "ext_source_2", "ext_source_3"]].mean(axis=1)
    assert np.allclose(s.ext_source_mean, m)


def test_compare_alerts_on_shift_and_stays_quiet_on_same_population(tmp_path):
    cfg = load_config()
    ref, same = _frame(6000, 1), _frame(6000, 2)
    cats, nums = ["contract_type"], [c for c in ref.columns if c not in ("contract_type", "prediction")]
    quiet = compare(ref, same, cats, nums, cfg, tmp_path)
    assert quiet["status"] == "OK" and quiet["n_alerts"] == 0
    loud = compare(ref, simulate_shift(same, 0), cats, nums, cfg, tmp_path)
    assert loud["status"] == "ALERT"
    checks = {(a["check"], a.get("feature")) for a in loud["alerts"]}
    assert ("missing_rate_increase", "ext_source_3") in checks
    assert (tmp_path / "drift_report.html").exists() and (tmp_path / "data_quality_report.html").exists()
