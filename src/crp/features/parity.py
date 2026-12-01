"""DuckDB SQL vs PySpark parity for the instalment behaviour features."""
from __future__ import annotations

import time

import duckdb
import numpy as np

from crp.config import load_config, p, write_json
from crp.features.build import _params, _sql
from crp.features.spark_features import INST_FEATURES, installment_features_spark


def spark_parity(cfg: dict | None = None, write: bool = True) -> dict:
    cfg = cfg or load_config()
    t = time.time()
    sp = installment_features_spark(cfg)
    t_spark = time.time() - t
    t = time.time()
    dd = duckdb.connect().sql(_sql("installments", **_params(cfg, True))).df()
    t_sql = time.time() - t
    m = dd.merge(sp, on="SK_ID_CURR", suffixes=("_sql", "_spark"), how="outer", indicator=True)
    res = {"applicants_sql": len(dd), "applicants_spark": len(sp),
           "unmatched": int((m["_merge"] != "both").sum()),
           "seconds_spark": round(t_spark, 1), "seconds_duckdb": round(t_sql, 1), "features": {}}
    for f in INST_FEATURES:
        a, b = m[f + "_sql"].astype(float), m[f + "_spark"].astype(float)
        res["features"][f] = {"null_mismatch": int((a.isna() != b.isna()).sum()),
                              "max_abs_diff": float(np.nanmax(np.abs(a - b))) if len(a) else 0.0}
    res["passed"] = res["unmatched"] == 0 and all(
        v["null_mismatch"] == 0 and v["max_abs_diff"] < 1e-6 for v in res["features"].values())
    if write:
        write_json(res, p(cfg, "reports", "features", "spark_parity.json"))
    return res


if __name__ == "__main__":
    print(spark_parity()["passed"])
