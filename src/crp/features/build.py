"""Step 2 - build the applicant feature table from SQL (DuckDB) or PySpark, and save it as
immutable, versioned Parquet: data/features/v<version>/features.parquet + manifest.json.

Every SQL block is parameterised by the point-in-time cutoff ($as_of_day / $as_of_month), so
the leakage check (step 3) can rebuild the same features *without* the cutoff and diff them.
"""
from __future__ import annotations

import logging
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from string import Template

import duckdb
import pandas as pd

from crp.config import ROOT, ensure_dir, file_sha256, load_config, p, read_json, write_json
from crp.features.registry import REGISTRY_PATH, check_against_registry, load_registry

log = logging.getLogger(__name__)
SQL_DIR = Path(__file__).parent / "sql"
BLOCKS = ["bureau", "previous_application", "installments", "pos_cash", "credit_card"]
NO_CUTOFF = 10**9   # "naive" mode for the leakage diff: every event is visible


def _sql(name: str, **params) -> str:
    return Template((SQL_DIR / f"{name}.sql").read_text()).substitute(**params)


def _params(cfg: dict, point_in_time: bool) -> dict:
    src = {t: f"read_parquet('{(p(cfg, 'interim') / f'{t}.parquet').as_posix()}')" for t in cfg["tables"]}
    as_of = cfg["features"]["as_of_day"] if point_in_time else NO_CUTOFF
    return {**src, "as_of_day": as_of, "as_of_month": as_of if point_in_time else NO_CUTOFF}


def compute_features(cfg: dict, point_in_time: bool = True, engine: str | None = None,
                     ids: list[int] | None = None) -> pd.DataFrame:
    """Return one row per applicant (train + test) with all registry features."""
    engine = engine or cfg["features"]["engine"]
    prm = _params(cfg, point_in_time)
    con = duckdb.connect()
    con.sql("SET preserve_insertion_order = false")
    apps = (f"(SELECT *, TARGET AS _target, 'train' AS dataset FROM {prm['application_train']} "
            f"UNION ALL BY NAME SELECT *, NULL AS _target, 'test' AS dataset FROM {prm['application_test']})")
    if ids is not None:
        con.register("_ids", pd.DataFrame({"SK_ID_CURR": ids}))
        apps = f"(SELECT a.* FROM {apps} a SEMI JOIN _ids USING (SK_ID_CURR))"
    con.sql(f"CREATE TEMP TABLE app AS SELECT f.*, a._target AS TARGET, a.dataset FROM "
            f"({_sql('application', **{**prm, 'applications': apps})}) f JOIN {apps} a USING (SK_ID_CURR)")
    for block in BLOCKS:
        t = time.time()
        if block == "installments" and engine == "spark":
            from crp.features.spark_features import installment_features_spark
            con.register("_spark_inst", installment_features_spark(cfg, point_in_time))
            con.sql("CREATE TEMP TABLE f_installments AS SELECT * FROM _spark_inst")
        else:
            con.sql(f"CREATE TEMP TABLE f_{block} AS {_sql(block, **prm)}")
        log.info("block %-22s %.1fs", block, time.time() - t)
    joins = " ".join(f"LEFT JOIN f_{b} USING (SK_ID_CURR)" for b in BLOCKS)
    df = con.sql(f"""
        SELECT app.*, {', '.join(f'f_{b}.* EXCLUDE (SK_ID_CURR)' for b in BLOCKS)},
               bureau_active_debt_total / NULLIF(amt_income_total, 0) AS bureau_debt_income_ratio
        FROM app {joins}
        ORDER BY SK_ID_CURR
    """).df()
    cat_cols = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype) in ("string", "str")]
    for c in cat_cols:
        if c != "dataset":
            df[c] = df[c].astype("category")
    return df


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def build_features(cfg: dict | None = None, force: bool = False) -> Path:
    cfg = cfg or load_config()
    version = cfg["features"]["version"]
    out_dir = p(cfg, "features", f"v{version}")
    reg_hash = file_sha256(REGISTRY_PATH)
    data_hash = read_json(p(cfg, "interim", "manifest.json"))["data_hash"]
    mpath = out_dir / "manifest.json"
    if mpath.exists() and not force:
        m = read_json(mpath)
        if m["registry_sha256"] == reg_hash and m["data_hash"] == data_hash:
            log.info("feature set v%s already built for this data + registry; skipping", version)
            return out_dir
        raise RuntimeError(f"v{version} exists but registry or data changed: bump features.version "
                           "in configs/config.yaml (feature versions are immutable)")
    t = time.time()
    df = compute_features(cfg)
    registry = load_registry()
    check_against_registry(df, registry)   # every column documented, every entry built
    ensure_dir(out_dir)
    df.to_parquet(out_dir / "features.parquet", index=False)
    feats = [f["name"] for f in registry["features"]]
    manifest = {
        "feature_version": version, "registry_version": registry["version"],
        "registry_sha256": reg_hash, "data_hash": data_hash,
        "engine": cfg["features"]["engine"], "git_sha": _git_sha(),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "rows": len(df), "rows_train": int((df.dataset == "train").sum()),
        "rows_test": int((df.dataset == "test").sum()), "n_features": len(feats),
        "features_sha256": file_sha256(out_dir / "features.parquet"),
        "null_rate": {f: round(float(df[f].isna().mean()), 4) for f in feats},
        "build_seconds": round(time.time() - t, 1),
    }
    write_json(manifest, mpath)
    write_json({k: v for k, v in manifest.items() if k != "null_rate"} |
               {"features": feats}, p(cfg, "reports", "features", f"manifest_v{version}.json"))
    log.info("built %d features x %d applicants in %.0fs -> %s", len(feats), len(df), time.time() - t, out_dir)
    return out_dir


def load_features(cfg: dict, version: str | None = None) -> pd.DataFrame:
    version = version or cfg["features"]["version"]
    return pd.read_parquet(p(cfg, "features", f"v{version}", "features.parquet"))


if __name__ == "__main__":
    build_features()
