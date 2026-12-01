"""Prefect 3 flow: validate -> build features -> leakage gate -> train -> evaluate -> embed -> drift.

    python orchestration/prefect_flow.py                 # run once, locally
    python orchestration/prefect_flow.py --serve         # register a daily schedule (06:00 UTC)

Every task wraps the same stage function as the CLI (`python -m crp.pipeline <stage>`), so
the orchestrator holds no business logic. A failed validation or leakage gate raises and stops
the flow before any model is trained or registered.
"""
from __future__ import annotations

import sys

from prefect import flow, get_run_logger, task

from crp import pipeline
from crp.config import load_config, set_seed


def _stage(name: str, retries: int = 0):
    @task(name=name, retries=retries, retry_delay_seconds=30)
    def run(cfg: dict) -> str:
        get_run_logger().info("running stage %s", name)
        pipeline.STAGES[name](cfg)
        return name
    return run


validate = _stage("validate")
features = _stage("features")
leakage = _stage("leakage")
train = _stage("train")
evaluate = _stage("evaluate")
embed = _stage("embed")
monitor = _stage("monitor", retries=1)


@flow(name="credit-risk-pipeline", log_prints=True)
def credit_risk_pipeline(config_path: str | None = None) -> list[str]:
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    done = [validate(cfg), features(cfg), leakage(cfg), train(cfg), evaluate(cfg)]
    # embeddings and monitoring only depend on the champion / features, not on each other
    e, m = embed.submit(cfg), monitor.submit(cfg)
    return done + [e.result(), m.result()]


if __name__ == "__main__":
    if "--serve" in sys.argv:
        credit_risk_pipeline.serve(name="daily", cron="0 6 * * *")
    else:
        print(credit_risk_pipeline())
