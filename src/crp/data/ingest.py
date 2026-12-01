"""Raw CSV -> typed Parquet (data/interim) with a content hash manifest.

The manifest's `data_hash` is logged with every model run so a result can always be traced
back to the exact bytes it was trained on.
"""
from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path

import duckdb

from crp.config import ensure_dir, file_sha256, load_config, p, read_json, write_json

log = logging.getLogger(__name__)


def _hash_cached(csv: Path, cache: dict) -> str:
    """sha256 of a raw file, cached on (size, mtime) so re-runs are fast."""
    st = csv.stat()
    key = f"{csv.name}:{st.st_size}:{int(st.st_mtime)}"
    if key not in cache:
        cache[key] = file_sha256(csv)
    return cache[key]


def ingest(cfg: dict | None = None, force: bool = False) -> dict:
    cfg = cfg or load_config()
    raw, interim = p(cfg, "raw"), ensure_dir(p(cfg, "interim"))
    manifest_path = interim / "manifest.json"
    old = read_json(manifest_path) if manifest_path.exists() else {}
    cache = old.get("_hash_cache", {})

    files = {}
    con = duckdb.connect()
    for name, fname in cfg["tables"].items():
        csv = raw / fname
        if not csv.exists():
            raise FileNotFoundError(f"Missing raw table {csv}. See README 'Get the data'.")
        sha = _hash_cached(csv, cache)
        out = interim / f"{name}.parquet"
        if force or not out.exists() or old.get("files", {}).get(name, {}).get("sha256") != sha:
            t = time.time()
            # sample_size=-1: infer types from the whole file (sparse columns otherwise mis-typed)
            con.sql(f"COPY (SELECT * FROM read_csv_auto('{csv.as_posix()}', sample_size=-1)) "
                    f"TO '{out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
            log.info("ingested %s in %.1fs", name, time.time() - t)
        rows = con.sql(f"SELECT count(*) FROM '{out.as_posix()}'").fetchall()[0][0]
        files[name] = {"csv": fname, "sha256": sha, "rows": rows, "parquet": out.name}

    data_hash = hashlib.sha256("".join(files[k]["sha256"] for k in sorted(files)).encode()).hexdigest()
    manifest = {"data_hash": data_hash, "files": files, "_hash_cache": cache}
    write_json(manifest, manifest_path)
    log.info("data_hash=%s", data_hash[:12])
    return manifest


if __name__ == "__main__":
    ingest()
