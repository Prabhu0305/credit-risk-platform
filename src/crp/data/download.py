"""Download the Kaggle 'home-credit-default-risk' competition files into data/raw.

Credentials: env KAGGLE_API_TOKEN, or `key` in ./kaggle.json or ~/.kaggle/kaggle.json
(git-ignored). You must first accept the competition rules on kaggle.com.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

from crp.config import ROOT, ensure_dir, load_config, p

log = logging.getLogger(__name__)
URL = "https://www.kaggle.com/api/v1/competitions/data/download-all/home-credit-default-risk"


def _token() -> str:
    if tok := os.environ.get("KAGGLE_API_TOKEN"):
        return tok
    for f in (ROOT / "kaggle.json", Path.home() / ".kaggle" / "kaggle.json"):
        if f.exists():
            return json.loads(f.read_text())["key"]
    raise RuntimeError("No Kaggle token: set KAGGLE_API_TOKEN or create kaggle.json")


def download(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    raw = ensure_dir(p(cfg, "raw"))
    if all((raw / f).exists() for f in cfg["tables"].values()):
        log.info("raw data already present in %s", raw)
        return raw
    zpath = raw / "home-credit-default-risk.zip"
    req = urllib.request.Request(URL, headers={"Authorization": f"Bearer {_token()}"})
    log.info("downloading ~720 MB ...")
    with urllib.request.urlopen(req) as r, open(zpath, "wb") as f:   # noqa: S310 (fixed https URL)
        shutil.copyfileobj(r, f)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(raw)
    zpath.unlink()
    return raw


if __name__ == "__main__":
    download()
