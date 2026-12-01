import glob
import os
import shutil

import pytest

from crp.config import ROOT

has_java = bool(os.environ.get("JAVA_HOME") or shutil.which("java") or glob.glob(str(ROOT / "tools" / "jdk*")))


@pytest.mark.spark
@pytest.mark.skipif(not has_java, reason="Java not available for PySpark")
def test_spark_matches_duckdb_on_synthetic(synth_cfg):
    from crp.features.parity import spark_parity
    res = spark_parity(synth_cfg, write=False)
    assert res["passed"], res
