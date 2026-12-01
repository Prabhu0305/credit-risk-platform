"""pandera schemas: one contract per raw table.

Only columns that downstream features or the model rely on are constrained; the remaining
columns are still profiled (nulls, ranges) by `validation.run`. `strict=False` lets new,
unused columns through, while a *missing* required column fails the contract.
"""
from __future__ import annotations

import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

DAYS_SENTINEL = 365243   # Home Credit's code for "not applicable / unknown" in DAYS_* columns

CONTRACT_TYPES = ["Cash loans", "Revolving loans"]
BUREAU_ACTIVE = ["Active", "Closed", "Sold", "Bad debt"]
BB_STATUS = ["0", "1", "2", "3", "4", "5", "C", "X"]
PREV_STATUS = ["Approved", "Canceled", "Refused", "Unused offer"]


def _id(unique: bool = False) -> Column:
    return Column(int, Check.gt(0), nullable=False, unique=unique)


def _nonneg(nullable: bool = True) -> Column:
    return Column(float, Check.ge(0), nullable=nullable, coerce=True)


def _application(with_target: bool) -> DataFrameSchema:
    cols = {
        "SK_ID_CURR": _id(unique=True),
        "NAME_CONTRACT_TYPE": Column(str, Check.isin(CONTRACT_TYPES)),
        "CODE_GENDER": Column(str, Check.isin(["M", "F", "XNA"])),
        "AMT_INCOME_TOTAL": Column(float, Check.gt(0), coerce=True),
        "AMT_CREDIT": Column(float, Check.gt(0), coerce=True),
        "AMT_ANNUITY": _nonneg(),
        "AMT_GOODS_PRICE": _nonneg(),
        # 18-70 years old at application
        "DAYS_BIRTH": Column(int, Check.in_range(-70 * 366, -18 * 365)),
        # employment start is in the past, or the documented sentinel
        "DAYS_EMPLOYED": Column(int, Check(lambda s: (s <= 0) | (s == DAYS_SENTINEL),
                                           name="le0_or_sentinel")),
        "EXT_SOURCE_1": Column(float, Check.in_range(0, 1), nullable=True),
        "EXT_SOURCE_2": Column(float, Check.in_range(0, 1), nullable=True),
        "EXT_SOURCE_3": Column(float, Check.in_range(0, 1), nullable=True),
        "CNT_CHILDREN": Column(int, Check.ge(0)),
        "REGION_RATING_CLIENT": Column(int, Check.isin([1, 2, 3])),
    }
    if with_target:
        cols["TARGET"] = Column(int, Check.isin([0, 1]), nullable=False)
    return DataFrameSchema(cols, strict=False, name="application")


SCHEMAS: dict[str, DataFrameSchema] = {
    "application_train": _application(with_target=True),
    "application_test": _application(with_target=False),
    "bureau": DataFrameSchema({
        "SK_ID_CURR": _id(),
        "SK_ID_BUREAU": _id(unique=True),
        "CREDIT_ACTIVE": Column(str, Check.isin(BUREAU_ACTIVE)),
        "DAYS_CREDIT": Column(int, Check.le(0)),
        "CREDIT_DAY_OVERDUE": Column(int, Check.ge(0)),
        "AMT_CREDIT_SUM": _nonneg(),
        "AMT_CREDIT_SUM_OVERDUE": _nonneg(),
        "CNT_CREDIT_PROLONG": Column(int, Check.ge(0)),
    }, strict=False, name="bureau"),
    "bureau_balance": DataFrameSchema({
        "SK_ID_BUREAU": _id(),
        "MONTHS_BALANCE": Column(int, Check.le(0)),
        "STATUS": Column(str, Check.isin(BB_STATUS)),
    }, strict=False, unique=["SK_ID_BUREAU", "MONTHS_BALANCE"], name="bureau_balance"),
    "previous_application": DataFrameSchema({
        "SK_ID_PREV": _id(unique=True),
        "SK_ID_CURR": _id(),
        "NAME_CONTRACT_STATUS": Column(str, Check.isin(PREV_STATUS)),
        "DAYS_DECISION": Column(int, Check.lt(0)),
        "AMT_APPLICATION": _nonneg(),
        "AMT_CREDIT": _nonneg(),
    }, strict=False, name="previous_application"),
    "installments_payments": DataFrameSchema({
        "SK_ID_PREV": _id(),
        "SK_ID_CURR": _id(),
        "DAYS_INSTALMENT": Column(float, Check.le(0), coerce=True),
        "DAYS_ENTRY_PAYMENT": Column(float, Check.le(0), nullable=True, coerce=True),
        "AMT_INSTALMENT": _nonneg(nullable=False),
        "AMT_PAYMENT": _nonneg(),
    }, strict=False, name="installments_payments"),
    "credit_card_balance": DataFrameSchema({
        "SK_ID_PREV": _id(),
        "SK_ID_CURR": _id(),
        "MONTHS_BALANCE": Column(int, Check.lt(0)),
        "AMT_CREDIT_LIMIT_ACTUAL": _nonneg(nullable=False),
        "SK_DPD": Column(int, Check.ge(0)),
    }, strict=False, unique=["SK_ID_PREV", "MONTHS_BALANCE"], name="credit_card_balance"),
    "pos_cash_balance": DataFrameSchema({
        "SK_ID_PREV": _id(),
        "SK_ID_CURR": _id(),
        "MONTHS_BALANCE": Column(int, Check.lt(0)),
        "CNT_INSTALMENT_FUTURE": _nonneg(),
        "SK_DPD": Column(int, Check.ge(0)),
    }, strict=False, unique=["SK_ID_PREV", "MONTHS_BALANCE"], name="pos_cash_balance"),
}

# Child table -> (child key, parent table(s), parent key). Parents may be a union of tables.
FOREIGN_KEYS = [
    ("bureau", "SK_ID_CURR", ["application_train", "application_test"], "SK_ID_CURR"),
    ("bureau_balance", "SK_ID_BUREAU", ["bureau"], "SK_ID_BUREAU"),
    ("previous_application", "SK_ID_CURR", ["application_train", "application_test"], "SK_ID_CURR"),
    ("installments_payments", "SK_ID_CURR", ["application_train", "application_test"], "SK_ID_CURR"),
    ("installments_payments", "SK_ID_PREV", ["previous_application"], "SK_ID_PREV"),
    ("credit_card_balance", "SK_ID_CURR", ["application_train", "application_test"], "SK_ID_CURR"),
    ("credit_card_balance", "SK_ID_PREV", ["previous_application"], "SK_ID_PREV"),
    ("pos_cash_balance", "SK_ID_CURR", ["application_train", "application_test"], "SK_ID_CURR"),
    ("pos_cash_balance", "SK_ID_PREV", ["previous_application"], "SK_ID_PREV"),
]

__all__ = ["SCHEMAS", "FOREIGN_KEYS", "DAYS_SENTINEL", "pa"]
