import pytest

from crp.config import config_for
from crp.data.ingest import ingest
from crp.data.synthetic import write_raw


@pytest.fixture(scope="session")
def synth_cfg(tmp_path_factory):
    """A full synthetic workspace: raw CSVs -> ingested parquet, paths re-rooted to tmp."""
    root = tmp_path_factory.mktemp("synth")
    cfg = config_for(root)
    write_raw(root / "raw", seed=0)
    ingest(cfg)
    return cfg
