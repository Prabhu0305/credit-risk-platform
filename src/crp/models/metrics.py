"""Credit-risk evaluation metrics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def ks_statistic(y, p) -> float:
    """Kolmogorov-Smirnov: max separation between the score CDFs of goods and bads."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def approval_threshold(p, approval_rate: float) -> float:
    """Score cut-off that approves the `approval_rate` share with the lowest predicted risk."""
    return float(np.quantile(np.asarray(p), approval_rate))


def recall_at_approval(y, p, approval_rate: float, threshold: float | None = None) -> dict:
    """Approve the lowest-risk `approval_rate`; report defaulters caught by the declines
    (recall) and the bad rate left in the approved book."""
    y, p = np.asarray(y), np.asarray(p)
    thr = approval_threshold(p, approval_rate) if threshold is None else threshold
    declined = p > thr
    bads = y.sum()
    return {
        "threshold": thr,
        "approval_rate_actual": float(1 - declined.mean()),
        "recall_bads_declined": float(y[declined].sum() / bads) if bads else float("nan"),
        "bad_rate_approved": float(y[~declined].mean()) if (~declined).any() else float("nan"),
        "bad_rate_declined": float(y[declined].mean()) if declined.any() else float("nan"),
    }


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    """ECE over equal-frequency bins: sum_b |mean(p)-mean(y)| * n_b / n."""
    y, p = np.asarray(y), np.asarray(p)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    ece = 0.0
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            ece += abs(p[m].mean() - y[m].mean()) * m.mean()
    return float(ece)


def calibration_table(y, p, n_bins: int = 10) -> list[dict]:
    y, p = np.asarray(y), np.asarray(p)
    q = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, n_bins - 1)
    return [{"bin": int(b), "mean_pred": float(p[idx == b].mean()), "observed": float(y[idx == b].mean()),
             "n": int((idx == b).sum())} for b in range(n_bins) if (idx == b).any()]


def all_metrics(y, p, approval_rate: float, threshold: float | None = None) -> dict:
    y = np.asarray(y)
    r = recall_at_approval(y, p, approval_rate, threshold)
    auc = roc_auc_score(y, p)
    return {
        "roc_auc": float(auc), "gini": float(2 * auc - 1), "pr_auc": float(average_precision_score(y, p)),
        "ks": ks_statistic(y, p), "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "recall_at_approval": r["recall_bads_declined"], "bad_rate_approved": r["bad_rate_approved"],
        "approval_rate_actual": r["approval_rate_actual"], "base_rate": float(y.mean()),
    }
