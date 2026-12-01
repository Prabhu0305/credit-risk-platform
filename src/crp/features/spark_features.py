"""PySpark implementation of the instalment behaviour features (the largest table, 13.6M rows).

Mirrors features/sql/installments.sql one-for-one with the DataFrame + Window API, so the same
logic can run on a Spark cluster when data outgrows a single machine. Parity with the DuckDB
SQL is enforced by tests/test_spark_parity.py. Select with `features.engine: spark`.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import pandas as pd

from crp.config import ROOT, p

INST_FEATURES = ["inst_count", "inst_late_rate", "inst_late_rate_6m", "inst_late_rate_12m",
                 "inst_dpd_max", "inst_dpd_mean_12m", "inst_underpaid_rate", "inst_paid_ratio_mean",
                 "inst_days_since_last_payment", "inst_dpd_worsening_rate", "inst_max_late_streak"]


def _ensure_java() -> None:
    """Use the portable JDK in tools/ if JAVA_HOME is not already set (local Windows setup)."""
    if not os.environ.get("JAVA_HOME"):
        jdks = sorted(glob.glob(str(ROOT / "tools" / "jdk*")))
        if jdks:
            os.environ["JAVA_HOME"] = jdks[-1]
            os.environ["PATH"] = str(Path(jdks[-1]) / "bin") + os.pathsep + os.environ["PATH"]


def get_spark(app: str = "crp-features"):
    _ensure_java()
    import sys

    from pyspark.sql import SparkSession
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    return (SparkSession.builder.appName(app).master("local[*]")
            .config("spark.driver.memory", "6g")
            .config("spark.sql.shuffle.partitions", "16")
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.ui.enabled", "false")
            .getOrCreate())


def installment_features_spark(cfg: dict, point_in_time: bool = True, spark=None) -> pd.DataFrame:
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    spark = spark or get_spark()
    as_of = cfg["features"]["as_of_day"] if point_in_time else 10**9
    raw = spark.read.parquet(str(p(cfg, "interim", "installments_payments.parquet")))
    keys = ["SK_ID_CURR", "SK_ID_PREV", "NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER"]

    # 1) collapse partial payments -> one row per instalment
    inst = (raw.where((F.col("DAYS_INSTALMENT") < as_of) &
                      (F.col("DAYS_ENTRY_PAYMENT").isNull() | (F.col("DAYS_ENTRY_PAYMENT") < as_of)))
               .groupBy(*keys)
               .agg(F.min("DAYS_INSTALMENT").alias("due_day"), F.max("AMT_INSTALMENT").alias("amt_due"),
                    F.sum("AMT_PAYMENT").alias("amt_paid"), F.max("DAYS_ENTRY_PAYMENT").alias("paid_day")))

    flags = (inst
             .withColumn("is_late", F.when(F.col("paid_day").isNull() | (F.col("paid_day") > F.col("due_day")), 1).otherwise(0))
             .withColumn("dpd", F.greatest(F.coalesce(F.col("paid_day") - F.col("due_day"), F.lit(0.0)), F.lit(0.0)))
             .withColumn("is_underpaid", F.when(F.coalesce("amt_paid", F.lit(0.0)) < F.col("amt_due") - 0.01, 1).otherwise(0))
             .withColumn("paid_ratio", F.col("amt_paid") / F.when(F.col("amt_due") != 0, F.col("amt_due"))))

    # 2) window functions: LAG for deterioration, ROW_NUMBER difference for late streaks
    order = ["due_day", "NUM_INSTALMENT_NUMBER", "NUM_INSTALMENT_VERSION"]
    loan = Window.partitionBy("SK_ID_CURR", "SK_ID_PREV").orderBy(*order)
    loan_late = Window.partitionBy("SK_ID_CURR", "SK_ID_PREV", "is_late").orderBy(*order)
    prev_dpd = F.lag("dpd").over(loan)
    win = (flags.withColumn("dpd_worsened", F.when(F.col("dpd") > prev_dpd, 1).otherwise(0))
                .withColumn("has_prev", prev_dpd.isNotNull())
                .withColumn("island", F.row_number().over(loan) - F.row_number().over(loan_late)))
    streaks = (win.where("is_late = 1").groupBy("SK_ID_CURR", "SK_ID_PREV", "island").count()
                  .groupBy("SK_ID_CURR").agg(F.max("count").alias("inst_max_late_streak")))

    def avg_if(col, cond):
        return F.avg(F.when(cond, F.col(col)))

    agg = win.groupBy("SK_ID_CURR").agg(
        F.count(F.lit(1)).alias("inst_count"),
        F.avg("is_late").alias("inst_late_rate"),
        avg_if("is_late", F.col("due_day") >= -182).alias("inst_late_rate_6m"),
        avg_if("is_late", F.col("due_day") >= -365).alias("inst_late_rate_12m"),
        F.max("dpd").alias("inst_dpd_max"),
        avg_if("dpd", F.col("due_day") >= -365).alias("inst_dpd_mean_12m"),
        F.avg("is_underpaid").alias("inst_underpaid_rate"),
        F.avg("paid_ratio").alias("inst_paid_ratio_mean"),
        (-F.max("paid_day")).alias("inst_days_since_last_payment"),
        avg_if("dpd_worsened", F.col("has_prev")).alias("inst_dpd_worsening_rate"),
    )
    out = (agg.join(streaks, "SK_ID_CURR", "left")
              .withColumn("inst_max_late_streak", F.coalesce("inst_max_late_streak", F.lit(0)))
              .select("SK_ID_CURR", *INST_FEATURES))
    # collect via Arrow-free path (robust across pandas versions)
    rows = out.collect()
    return pd.DataFrame([r.asDict() for r in rows], columns=["SK_ID_CURR", *INST_FEATURES])
