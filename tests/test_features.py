"""Unit tests for the feature SQL on tiny hand-built tables with known answers."""
import duckdb
import numpy as np
import pandas as pd
import pytest

from crp.features.build import NO_CUTOFF, _sql, compute_features
from crp.features.registry import RegistryError, check_against_registry, load_registry


def run_block(block: str, as_of: int = 0, **tables) -> pd.DataFrame:
    con = duckdb.connect()
    for name, df in tables.items():
        con.register(name, df)
    return con.sql(_sql(block, **{n: n for n in tables}, as_of_day=as_of, as_of_month=as_of)).df()


def inst_rows(rows):
    return pd.DataFrame(rows, columns=["SK_ID_PREV", "SK_ID_CURR", "NUM_INSTALMENT_VERSION",
                                       "NUM_INSTALMENT_NUMBER", "DAYS_INSTALMENT",
                                       "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT", "AMT_PAYMENT"])


def test_installments_partial_payments_are_collapsed_before_lateness():
    # one instalment paid in two parts, both on time -> 1 instalment, not late, fully paid
    df = inst_rows([(1, 10, 1, 1, -100.0, -105.0, 100.0, 40.0),
                    (1, 10, 1, 1, -100.0, -101.0, 100.0, 60.0)])
    r = run_block("installments", installments_payments=df).iloc[0]
    assert r.inst_count == 1
    assert r.inst_late_rate == 0
    assert r.inst_underpaid_rate == 0
    assert r.inst_paid_ratio_mean == pytest.approx(1.0)


def test_installments_late_rate_windows_streak_and_worsening():
    # due days: -400 (late 10), -300 (late 20), -200 (on time), -100 (late 5), -50 (late 30)
    df = inst_rows([(1, 10, 1, 1, -400.0, -390.0, 50.0, 50.0),
                    (1, 10, 1, 2, -300.0, -280.0, 50.0, 50.0),
                    (1, 10, 1, 3, -200.0, -205.0, 50.0, 50.0),
                    (1, 10, 1, 4, -100.0, -95.0, 50.0, 50.0),
                    (1, 10, 1, 5, -50.0, -20.0, 50.0, 25.0)])
    r = run_block("installments", installments_payments=df).iloc[0]
    assert r.inst_late_rate == pytest.approx(4 / 5)
    assert r.inst_late_rate_12m == pytest.approx(3 / 4)       # due >= -365: -300,-200,-100,-50
    assert r.inst_late_rate_6m == pytest.approx(2 / 2)        # due >= -182: -100,-50
    assert r.inst_dpd_max == 30
    assert r.inst_max_late_streak == 2                         # (-400,-300) and (-100,-50)
    # dpd sequence 10,20,0,5,30 -> worsened at 20,5,30 out of 4 comparisons
    assert r.inst_dpd_worsening_rate == pytest.approx(3 / 4)
    assert r.inst_underpaid_rate == pytest.approx(1 / 5)
    assert r.inst_days_since_last_payment == 20


def test_installments_point_in_time_excludes_post_application_events():
    df = inst_rows([(1, 10, 1, 1, -30.0, -30.0, 50.0, 50.0),
                    (1, 10, 1, 2, 5.0, 40.0, 50.0, 50.0)])     # due + paid after application
    strict = run_block("installments", installments_payments=df).iloc[0]
    naive = run_block("installments", as_of=NO_CUTOFF, installments_payments=df).iloc[0]
    assert strict.inst_count == 1 and strict.inst_late_rate == 0
    assert naive.inst_count == 2 and naive.inst_late_rate == 0.5


def test_bureau_debt_utilisation_and_refresh_cutoff():
    bureau = pd.DataFrame({
        "SK_ID_CURR": [1, 1, 1], "SK_ID_BUREAU": [11, 12, 13],
        "CREDIT_ACTIVE": ["Active", "Active", "Closed"], "DAYS_CREDIT": [-100, -50, -900],
        "DAYS_CREDIT_UPDATE": [-10, 20, -800],                  # #12 refreshed after application
        "AMT_CREDIT_SUM": [1000.0, 5000.0, 400.0], "AMT_CREDIT_SUM_DEBT": [250.0, 5000.0, 0.0],
        "AMT_CREDIT_MAX_OVERDUE": [None, 10.0, 0.0], "CNT_CREDIT_PROLONG": [0, 1, 0]})
    bb = pd.DataFrame({"SK_ID_BUREAU": [11, 11, 11, 13], "MONTHS_BALANCE": [0, -1, -2, -30],
                       "STATUS": ["3", "1", "0", "C"]})
    r = run_block("bureau", bureau=bureau, bureau_balance=bb).iloc[0]
    assert r.bureau_credit_count == 2                           # #12 excluded
    assert r.bureau_debt_utilisation == pytest.approx(250 / 1000)
    assert r.bureau_bb_dpd_rate == pytest.approx(1 / 3)         # month 0 excluded: (-1:'1', -2:'0', -30:'C')
    assert r.bureau_bb_worst_status == 1                        # the '3' sits in month 0 -> excluded
    assert r.bureau_history_length_days == 900


def test_credit_card_latest_month_uses_row_number():
    cc = pd.DataFrame({"SK_ID_PREV": [1, 1, 2], "SK_ID_CURR": [5, 5, 5], "MONTHS_BALANCE": [-1, -2, -3],
                       "AMT_BALANCE": [900.0, 100.0, 0.0], "AMT_CREDIT_LIMIT_ACTUAL": [1000.0, 1000.0, 500.0],
                       "AMT_DRAWINGS_ATM_CURRENT": [0.0, 0.0, 0.0], "AMT_INST_MIN_REGULARITY": [50.0, 5.0, 0.0],
                       "AMT_PAYMENT_CURRENT": [10.0, 5.0, None], "SK_DPD": [0, 3, 0]})
    r = run_block("credit_card", credit_card_balance=cc).iloc[0]
    assert r.cc_utilisation_last == pytest.approx((0.9 + 0.0) / 2)   # card1 @-1, card2 @-3
    assert r.cc_utilisation_max == pytest.approx(0.9)
    assert r.cc_min_payment_miss_rate == pytest.approx(1 / 2)        # only months with min due > 0
    assert r.cc_dpd_rate == pytest.approx(1 / 3)


def test_application_ratios_and_sentinel(synth_cfg):
    df = compute_features(synth_cfg)
    sentinel = df.employment_sentinel_flag == 1
    assert sentinel.any()
    assert df.loc[sentinel, "employed_years"].isna().all()
    assert np.allclose(df.credit_income_ratio, df.amt_credit / df.amt_income_total)
    assert set(df.dataset) == {"train", "test"}
    assert df.loc[df.dataset == "test", "TARGET"].isna().all()


def test_feature_table_matches_registry(synth_cfg):
    df = compute_features(synth_cfg)
    reg = load_registry()
    check_against_registry(df, reg)
    assert df.SK_ID_CURR.is_unique
    assert 60 <= len(reg["features"]) <= 80


def test_registry_rejects_undocumented_feature(synth_cfg):
    df = compute_features(synth_cfg).assign(sneaky_feature=1.0)
    with pytest.raises(RegistryError):
        check_against_registry(df, load_registry())
