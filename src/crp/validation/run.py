"""Step 1 - data validation. Profiles every table, enforces pandera contracts and key
integrity across joins, writes reports/validation/*, and raises (non-zero exit) on failure.
"""
from __future__ import annotations

import logging
import sys
import time

import duckdb
import pandera.errors as pae

from crp.config import ensure_dir, load_config, p, write_json
from crp.validation.schemas import FOREIGN_KEYS, SCHEMAS

log = logging.getLogger(__name__)


class DataValidationError(RuntimeError):
    pass


def _src(cfg: dict, table: str) -> str:
    return f"'{(p(cfg, 'interim') / f'{table}.parquet').as_posix()}'"


def profile_table(con: duckdb.DuckDBPyConnection, src: str) -> dict:
    """Column profile (type, null rate, min/max, distinct approx) + full-row duplicates."""
    summ = con.sql(f"SUMMARIZE SELECT * FROM {src}").df()
    rows = con.sql(f"SELECT count(*) FROM {src}").fetchall()[0][0]
    dup = rows - con.sql(f"SELECT count(*) FROM (SELECT DISTINCT * FROM {src})").fetchall()[0][0]
    cols = {}
    for r in summ.itertuples():
        cols[r.column_name] = {
            "type": r.column_type,
            "null_pct": round(float(r.null_percentage), 3),
            "min": r.min, "max": r.max,
            "approx_unique": int(r.approx_unique),
            "mean": None if r.avg is None else r.avg,
        }
    return {"rows": rows, "n_columns": len(cols), "duplicate_rows": dup, "columns": cols}


def check_schema(con, src: str, table: str) -> dict:
    schema = SCHEMAS[table]
    cols = ", ".join(f'"{c}"' for c in schema.columns)
    df = con.sql(f"SELECT {cols} FROM {src}").df()
    try:
        schema.validate(df, lazy=True)
        return {"passed": True, "failures": []}
    except pae.SchemaErrors as e:
        fc = e.failure_cases
        summary = (fc.groupby(["column", "check"], dropna=False).size()
                   .reset_index(name="n_failures").to_dict("records"))
        return {"passed": False, "failures": summary}
    finally:
        del df


def check_foreign_keys(con, cfg: dict) -> list[dict]:
    out = []
    for child, ckey, parents, pkey in FOREIGN_KEYS:
        parent_sql = " UNION ".join(f"SELECT {pkey} AS k FROM {_src(cfg, t)}" for t in parents)
        rate, n = con.sql(f"""
            WITH c AS (SELECT DISTINCT {ckey} AS k FROM {_src(cfg, child)}),
                 par AS ({parent_sql})
            SELECT avg((par.k IS NULL)::INT), count(*) FROM c LEFT JOIN par USING (k)
        """).fetchall()[0]
        limit = cfg["validation"]["max_orphan_rate"][ckey]
        out.append({"child": child, "key": ckey, "parents": parents, "distinct_keys": n,
                    "orphan_rate": round(rate, 5), "limit": limit, "passed": rate <= limit})
    return out


def validate(cfg: dict | None = None, raise_on_fail: bool = True) -> dict:
    cfg = cfg or load_config()
    out_dir = ensure_dir(p(cfg, "reports", "validation"))
    con = duckdb.connect()
    report = {"tables": {}, "foreign_keys": [], "passed": True}
    for table in cfg["tables"]:
        t = time.time()
        src = _src(cfg, table)
        prof = profile_table(con, src)
        write_json(prof, out_dir / "profiles" / f"{table}.json")
        sch = check_schema(con, src, table)
        report["tables"][table] = {"rows": prof["rows"], "columns": prof["n_columns"],
                                   "duplicate_rows": prof["duplicate_rows"], "schema": sch}
        if not sch["passed"] or prof["duplicate_rows"] > 0:
            report["passed"] = False
        log.info("%-22s rows=%-9d schema=%s dup=%d (%.1fs)", table, prof["rows"],
                 "PASS" if sch["passed"] else "FAIL", prof["duplicate_rows"], time.time() - t)
    report["foreign_keys"] = check_foreign_keys(con, cfg)
    if not all(fk["passed"] for fk in report["foreign_keys"]):
        report["passed"] = False
    write_json(report, out_dir / "validation_report.json")
    if not report["passed"] and raise_on_fail:
        raise DataValidationError(f"Validation failed - see {out_dir / 'validation_report.json'}")
    log.info("validation %s", "PASSED" if report["passed"] else "FAILED")
    return report


if __name__ == "__main__":
    try:
        validate()
    except DataValidationError as e:
        log.error(str(e))
        sys.exit(1)
