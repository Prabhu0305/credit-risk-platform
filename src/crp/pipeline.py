"""Pipeline CLI. Each stage is independently runnable and idempotent:

    python -m crp.pipeline validate      # ingest raw CSV -> parquet, validate, dataset cards
    python -m crp.pipeline features      # SQL/PySpark features -> data/features/v<version>/
    python -m crp.pipeline leakage       # split hygiene, target-proxy and point-in-time checks
    python -m crp.pipeline train         # logreg + LightGBM -> MLflow, register champion
    python -m crp.pipeline evaluate      # test metrics, segments, calibration, SHAP
    python -m crp.pipeline embed         # autoencoder embeddings + FAISS similar-applicant eval
    python -m crp.pipeline monitor       # Evidently drift + PSI alerts on later / shifted batches
    python -m crp.pipeline all           # every stage in order
"""
from __future__ import annotations

import argparse
import logging
import sys

from crp.config import load_config, set_seed

log = logging.getLogger("crp.pipeline")


def stage_validate(cfg):
    from crp.data.ingest import ingest
    from crp.validation.cards import build_cards
    from crp.validation.run import validate
    ingest(cfg)
    validate(cfg)          # raises DataValidationError -> non-zero exit
    build_cards(cfg)


def stage_features(cfg):
    from crp.features.build import build_features
    build_features(cfg)


def stage_leakage(cfg):
    from crp.leakage import run_leakage_checks
    run_leakage_checks(cfg)


def stage_train(cfg):
    from crp.models.train import train_all
    train_all(cfg)


def stage_evaluate(cfg):
    from crp.models.evaluate import evaluate
    evaluate(cfg)


def stage_embed(cfg):
    from crp.embeddings.autoencoder import train_embeddings
    from crp.embeddings.similar import evaluate_embeddings
    train_embeddings(cfg)
    evaluate_embeddings(cfg)


def stage_monitor(cfg):
    from crp.monitoring.drift import run_monitoring
    run_monitoring(cfg)


STAGES = {"validate": stage_validate, "features": stage_features, "leakage": stage_leakage,
          "train": stage_train, "evaluate": stage_evaluate, "embed": stage_embed,
          "monitor": stage_monitor}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="crp.pipeline")
    ap.add_argument("stages", nargs="+", choices=[*STAGES, "all"])
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    stages = list(STAGES) if "all" in args.stages else args.stages
    for s in stages:
        log.info("=== stage: %s ===", s)
        try:
            STAGES[s](cfg)
        except Exception:
            log.exception("stage %s failed", s)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
