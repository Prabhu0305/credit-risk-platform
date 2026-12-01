"""Airflow DAG mirroring orchestration/prefect_flow.py, for teams standardised on Airflow.

Each task shells out to the same idempotent CLI stage, so Airflow and Prefect run identical
code. Mounted into the `airflow` service of docker-compose (profile `airflow`).
"""
from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT = "/opt/crp"
STAGE = f"cd {PROJECT} && python -m crp.pipeline {{stage}}"

with DAG(
    dag_id="credit_risk_pipeline",
    description="validate -> features -> leakage -> train -> evaluate -> embed / drift report",
    schedule="0 6 * * *",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=5), "owner": "credit-risk-data-team"},
    tags=["credit-risk", "ml"],
) as dag:
    tasks = {s: BashOperator(task_id=s, bash_command=STAGE.format(stage=s))
             for s in ["validate", "features", "leakage", "train", "evaluate", "embed", "monitor"]}
    tasks["validate"] >> tasks["features"] >> tasks["leakage"] >> tasks["train"] >> tasks["evaluate"]
    tasks["evaluate"] >> [tasks["embed"], tasks["monitor"]]
