"""Schema-faithful synthetic Home Credit tables for tests and CI (no real data needed).

Values are random but respect the real contracts (keys, ranges, sentinels, categorical
domains), and the default probability depends on a few drivers so models can learn something.
Contains no personal data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from crp.config import ensure_dir

APP_FILES = {
    "application_train": "application_train.csv", "application_test": "application_test.csv",
    "bureau": "bureau.csv", "bureau_balance": "bureau_balance.csv",
    "previous_application": "previous_application.csv",
    "installments_payments": "installments_payments.csv",
    "credit_card_balance": "credit_card_balance.csv", "pos_cash_balance": "POS_CASH_balance.csv",
}


def _applications(rng, ids, with_target: bool) -> pd.DataFrame:
    n = len(ids)
    income = rng.lognormal(11.9, 0.5, n).round(-2)
    credit = (income * rng.uniform(1, 6, n)).round(-2)
    ext3 = rng.uniform(0, 1, n)
    days_emp = -rng.integers(30, 12000, n)
    days_emp[rng.random(n) < 0.15] = 365243
    df = pd.DataFrame({
        "SK_ID_CURR": ids,
        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n, p=[0.9, 0.1]),
        "CODE_GENDER": rng.choice(["M", "F"], n),
        "NAME_FAMILY_STATUS": rng.choice(["Married", "Single / not married", "Widow"], n),
        "CNT_CHILDREN": rng.integers(0, 4, n),
        "AMT_INCOME_TOTAL": income, "AMT_CREDIT": credit,
        "AMT_ANNUITY": (credit / rng.uniform(10, 40, n)).round(1),
        "AMT_GOODS_PRICE": (credit * rng.uniform(0.8, 1.0, n)).round(-2),
        "NAME_INCOME_TYPE": rng.choice(["Working", "Pensioner", "Commercial associate", "State servant"], n),
        "NAME_EDUCATION_TYPE": rng.choice(["Secondary / secondary special", "Higher education"], n),
        "NAME_HOUSING_TYPE": rng.choice(["House / apartment", "With parents", "Rented apartment"], n),
        "OCCUPATION_TYPE": rng.choice(["Laborers", "Sales staff", "Core staff", None], n),
        "ORGANIZATION_TYPE": rng.choice(["Business Entity Type 3", "Self-employed", "XNA", "Other"], n),
        "DAYS_BIRTH": -rng.integers(21 * 365, 68 * 365, n),
        "DAYS_EMPLOYED": days_emp,
        "DAYS_ID_PUBLISH": -rng.integers(0, 7000, n),
        "DAYS_LAST_PHONE_CHANGE": -rng.integers(0, 4000, n).astype(float),
        "CNT_FAM_MEMBERS": rng.integers(1, 6, n).astype(float),
        "REGION_RATING_CLIENT": rng.choice([1, 2, 3], n, p=[0.1, 0.75, 0.15]),
        "EXT_SOURCE_1": np.where(rng.random(n) < 0.5, np.nan, rng.uniform(0, 1, n)),
        "EXT_SOURCE_2": rng.uniform(0, 1, n),
        "EXT_SOURCE_3": np.where(rng.random(n) < 0.2, np.nan, ext3),
        "AMT_REQ_CREDIT_BUREAU_YEAR": rng.integers(0, 6, n).astype(float),
        **{f"FLAG_DOCUMENT_{i}": rng.integers(0, 2, n) for i in (2, 3, 6, 8)},
    })
    if with_target:
        logit = -2.6 + 2.0 * (0.5 - ext3) + 0.3 * (credit / income > 4) + rng.normal(0, 0.5, n)
        df.insert(1, "TARGET", (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int))
    return df


def make_tables(n_train: int = 600, n_test: int = 150, seed: int = 0) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    train_ids = np.arange(100001, 100001 + n_train)
    test_ids = np.arange(200001, 200001 + n_test)
    all_ids = np.concatenate([train_ids, test_ids])
    t = {"application_train": _applications(rng, train_ids, True),
         "application_test": _applications(rng, test_ids, False)}

    # bureau: 0-5 credits per applicant
    cur = np.repeat(all_ids, rng.integers(0, 6, len(all_ids)))
    nb = len(cur)
    active = rng.choice(["Active", "Closed"], nb, p=[0.4, 0.6])
    csum = rng.lognormal(12, 1, nb).round(-2)
    t["bureau"] = pd.DataFrame({
        "SK_ID_CURR": cur, "SK_ID_BUREAU": np.arange(5000001, 5000001 + nb),
        "CREDIT_ACTIVE": active, "CREDIT_CURRENCY": "currency 1",
        "DAYS_CREDIT": -rng.integers(1, 2900, nb), "CREDIT_DAY_OVERDUE": rng.choice([0, 0, 0, 30], nb),
        "DAYS_CREDIT_ENDDATE": rng.integers(-2000, 2000, nb).astype(float),
        "AMT_CREDIT_MAX_OVERDUE": np.where(rng.random(nb) < 0.6, np.nan, rng.exponential(2000, nb)),
        "CNT_CREDIT_PROLONG": rng.choice([0, 0, 0, 1], nb), "AMT_CREDIT_SUM": csum,
        "AMT_CREDIT_SUM_DEBT": np.where(active == "Active", csum * rng.uniform(0, 1, nb), 0.0),
        "AMT_CREDIT_SUM_OVERDUE": 0.0, "CREDIT_TYPE": "Consumer credit",
        "DAYS_CREDIT_UPDATE": -rng.integers(0, 1000, nb),
    })
    # bureau_balance: 1-12 consecutive months per bureau credit, ending at month 0 or earlier
    bid = np.repeat(t["bureau"]["SK_ID_BUREAU"].to_numpy(), m := rng.integers(1, 13, nb))
    end = np.repeat(-rng.integers(0, 6, nb), m)
    offs = np.concatenate([np.arange(k) for k in m])
    t["bureau_balance"] = pd.DataFrame({
        "SK_ID_BUREAU": bid, "MONTHS_BALANCE": end - offs,
        "STATUS": rng.choice(["0", "C", "X", "1", "2"], len(bid), p=[0.55, 0.25, 0.1, 0.07, 0.03])})

    # previous applications: 0-4 per applicant
    pcur = np.repeat(all_ids, rng.integers(0, 5, len(all_ids)))
    npv = len(pcur)
    pid = np.arange(1000001, 1000001 + npv)
    pcredit = rng.lognormal(11.5, 0.8, npv).round(-2)
    status = rng.choice(["Approved", "Refused", "Canceled", "Unused offer"], npv, p=[0.6, 0.2, 0.15, 0.05])
    t["previous_application"] = pd.DataFrame({
        "SK_ID_PREV": pid, "SK_ID_CURR": pcur, "NAME_CONTRACT_TYPE": "Consumer loans",
        "AMT_APPLICATION": (pcredit * rng.uniform(0.8, 1.1, npv)).round(-2), "AMT_CREDIT": pcredit,
        "NAME_CONTRACT_STATUS": status, "DAYS_DECISION": -rng.integers(1, 2900, npv),
        "CNT_PAYMENT": rng.choice([6.0, 12.0, 24.0], npv),
        "DAYS_FIRST_DUE": np.where(status == "Approved", -rng.integers(1, 2800, npv), 365243.0),
    })
    approved = t["previous_application"][status == "Approved"]

    # installments: 3-12 monthly instalments per approved loan, some late / partial payments
    rows = []
    for r in approved.itertuples():
        k = int(rng.integers(3, 13))
        first = r.DAYS_DECISION + 30
        for j in range(k):
            due = first + 30 * j
            if due >= 0:
                break
            amt = round(r.AMT_CREDIT / k, 2)
            late = int(rng.choice([0, 0, 0, 0, 5, 20]))
            pay_day = min(due + late, -1) - int(rng.integers(0, 3))
            if rng.random() < 0.1:   # partial payment split in two rows
                first_part = round(amt * 0.4, 2)
                rows += [(r.SK_ID_PREV, r.SK_ID_CURR, 1, j + 1, due, pay_day - 5, amt, first_part),
                         (r.SK_ID_PREV, r.SK_ID_CURR, 1, j + 1, due, pay_day, amt, round(amt - first_part, 2))]
            else:
                rows.append((r.SK_ID_PREV, r.SK_ID_CURR, 1, j + 1, due, pay_day, amt,
                             amt if rng.random() > 0.05 else round(amt * 0.5, 2)))
    t["installments_payments"] = pd.DataFrame(rows, columns=[
        "SK_ID_PREV", "SK_ID_CURR", "NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER",
        "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT", "AMT_PAYMENT"]).astype(
        {"DAYS_INSTALMENT": float, "DAYS_ENTRY_PAYMENT": float})

    # POS + credit card monthly snapshots for approved loans
    pos, cc = [], []
    for r in approved.itertuples():
        months = int(rng.integers(2, 10))
        last = -int(rng.integers(1, 24))
        is_card = rng.random() < 0.3
        limit = float(rng.choice([45000, 90000, 135000]))
        for j in range(months):
            mb = last - j
            dpd = int(rng.choice([0, 0, 0, 0, 0, 7, 40]))
            if is_card:
                bal = limit * rng.uniform(0, 1.1)
                min_due = bal * 0.05
                cc.append((r.SK_ID_PREV, r.SK_ID_CURR, mb, round(bal, 2), limit,
                           float(rng.choice([0, 0, 4500, 9000])), round(min_due, 2),
                           round(min_due * float(rng.choice([0, 1, 1, 1, 2])), 2), "Active", dpd))
            else:
                pos.append((r.SK_ID_PREV, r.SK_ID_CURR, mb, 12.0, float(max(12 - (months - j), 0)),
                            "Completed" if j == 0 and rng.random() < 0.3 else "Active", dpd))
    t["credit_card_balance"] = pd.DataFrame(cc, columns=[
        "SK_ID_PREV", "SK_ID_CURR", "MONTHS_BALANCE", "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL",
        "AMT_DRAWINGS_ATM_CURRENT", "AMT_INST_MIN_REGULARITY", "AMT_PAYMENT_CURRENT",
        "NAME_CONTRACT_STATUS", "SK_DPD"])
    t["pos_cash_balance"] = pd.DataFrame(pos, columns=[
        "SK_ID_PREV", "SK_ID_CURR", "MONTHS_BALANCE", "CNT_INSTALMENT", "CNT_INSTALMENT_FUTURE",
        "NAME_CONTRACT_STATUS", "SK_DPD"])
    return t


def write_raw(raw_dir: Path, tables: dict[str, pd.DataFrame] | None = None, **kw) -> Path:
    tables = tables or make_tables(**kw)
    ensure_dir(raw_dir)
    for name, df in tables.items():
        df.to_csv(raw_dir / APP_FILES[name], index=False)
    return raw_dir
