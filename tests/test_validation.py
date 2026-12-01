import pandas as pd
import pandera.errors as pae
import pytest

from crp.config import config_for
from crp.data.ingest import ingest
from crp.data.synthetic import make_tables, write_raw
from crp.validation.run import DataValidationError, validate
from crp.validation.schemas import SCHEMAS


def test_clean_synthetic_data_passes(synth_cfg):
    report = validate(synth_cfg)
    assert report["passed"]
    assert all(t["schema"]["passed"] for t in report["tables"].values())


def _broken_workspace(tmp_path, mutate):
    tables = make_tables(n_train=200, n_test=50, seed=1)
    mutate(tables)
    cfg = config_for(tmp_path)
    write_raw(tmp_path / "raw", tables)
    ingest(cfg)
    return cfg


@pytest.mark.parametrize("name,mutate", [
    ("invalid_target", lambda t: t["application_train"].loc.__setitem__((0, "TARGET"), 2)),
    ("duplicate_primary_key", lambda t: t.__setitem__(
        "application_train", pd.concat([t["application_train"], t["application_train"].iloc[[0]]]))),
    ("orphan_applicant_in_bureau", lambda t: t["bureau"].loc.__setitem__((0, "SK_ID_CURR"), 999999999)),
    ("out_of_range_ext_source", lambda t: t["application_train"].loc.__setitem__((3, "EXT_SOURCE_2"), 1.7)),
    ("future_bureau_credit", lambda t: t["bureau"].loc.__setitem__((0, "DAYS_CREDIT"), 30)),
])
def test_broken_data_fails_pipeline(tmp_path, name, mutate):
    cfg = _broken_workspace(tmp_path, mutate)
    with pytest.raises(DataValidationError):
        validate(cfg)
    report = validate(cfg, raise_on_fail=False)
    assert not report["passed"], name


def test_missing_required_column_fails_schema():
    df = make_tables(n_train=50, n_test=10)["application_train"].drop(columns=["AMT_CREDIT"])
    with pytest.raises(pae.SchemaError):
        SCHEMAS["application_train"].validate(df)


def test_days_employed_sentinel_is_allowed():
    df = make_tables(n_train=50, n_test=10)["application_train"]
    df.loc[0, "DAYS_EMPLOYED"] = 365243
    SCHEMAS["application_train"].validate(df)
