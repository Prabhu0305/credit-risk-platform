"""FAISS 'similar applicants' retrieval over the autoencoder embeddings.

The index holds the *training* applicants (cosine similarity = inner product on L2-normalised
vectors). Evaluation: for each held-out test applicant, the default rate among its k nearest
training neighbours is used as a score. Its ROC-AUC shows how much risk structure the
label-free embedding captures, compared with a PCA embedding of the same size.
"""
from __future__ import annotations

import logging
import time

import faiss
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from crp.config import load_config, p, write_json
from crp.embeddings.autoencoder import Embedder, emb_dir
from crp.features.build import load_features
from crp.split import labelled_splits

log = logging.getLogger(__name__)
SHOW_COLS = ["age_years", "amt_income_total", "credit_income_ratio", "ext_source_mean",
             "inst_late_rate", "bureau_active_count", "contract_type", "TARGET"]


class SimilarApplicants:
    def __init__(self, cfg: dict, embedder: Embedder | None = None):
        self.cfg = cfg
        self.embedder = embedder or Embedder(cfg)
        train = labelled_splits(load_features(cfg), cfg)["train"].reset_index(drop=True)
        self.ref = train
        self.index = faiss.IndexFlatIP(self.embedder.manifest["dim"])
        self.index.add(self.embedder.embed(train).astype(np.float32))

    def query(self, rows: pd.DataFrame, k: int | None = None):
        k = k or self.cfg["embeddings"]["k_neighbours"]
        sims, idx = self.index.search(self.embedder.embed(rows).astype(np.float32), k)
        return sims, idx

    def neighbours(self, row: pd.DataFrame, k: int | None = None) -> pd.DataFrame:
        sims, idx = self.query(row, k)
        out = self.ref.iloc[idx[0]][["SK_ID_CURR", *[c for c in SHOW_COLS if c in self.ref]]].copy()
        out.insert(1, "similarity", sims[0])
        return out


def _knn_score(train_emb, train_y, test_emb, k):
    index = faiss.IndexFlatIP(train_emb.shape[1])
    index.add(train_emb.astype(np.float32))
    _, idx = index.search(test_emb.astype(np.float32), k)
    return train_y[idx].mean(axis=1)


def evaluate_embeddings(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    k = cfg["embeddings"]["k_neighbours"]
    sim = SimilarApplicants(cfg)
    test = labelled_splits(load_features(cfg), cfg)["test"].reset_index(drop=True)
    ytr, yte = sim.ref["TARGET"].to_numpy(), test["TARGET"].to_numpy()

    t = time.time()
    test_emb = sim.embedder.embed(test)
    _, idx = sim.index.search(test_emb.astype(np.float32), k)
    latency_ms = (time.time() - t) / len(test) * 1000
    ae_auc = roc_auc_score(yte, ytr[idx].mean(axis=1))

    # baseline: PCA of the same preprocessed inputs, same dimension
    pre = sim.embedder.pre
    feats = sim.embedder.features
    Ptr = pre.transform(sim.ref[feats].astype(float))
    pca = PCA(n_components=sim.embedder.manifest["dim"], random_state=cfg["seed"]).fit(Ptr)

    def norm(z):
        return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)

    pca_tr, pca_te = norm(pca.transform(Ptr)), norm(pca.transform(pre.transform(test[feats].astype(float))))
    pca_auc = roc_auc_score(yte, _knn_score(pca_tr, ytr, pca_te, k))
    by_k = {kk: {"autoencoder": round(roc_auc_score(yte, _knn_score(sim.embedder.embed(sim.ref), ytr, test_emb, kk)), 4),
                 "pca_baseline": round(roc_auc_score(yte, _knn_score(pca_tr, ytr, pca_te, kk)), 4)} for kk in (10, 50)}

    # worked example: a defaulted test applicant and its nearest training applicants
    q = test[test.TARGET == 1].iloc[[0]]
    nb = sim.neighbours(q, 5)
    res = {"embedding_version": sim.embedder.manifest["embedding_version"], "dim": sim.embedder.manifest["dim"],
           "index": "faiss.IndexFlatIP (cosine)", "index_size": int(sim.index.ntotal), "k": k,
           "knn_default_rate_auc_test": {"autoencoder": round(ae_auc, 4), "pca_baseline": round(pca_auc, 4)},
           "knn_default_rate_auc_test_by_k": by_k,
           "embed_plus_search_ms_per_applicant": round(latency_ms, 4),
           "best_val_mse": sim.embedder.manifest["best_val_mse"]}
    out = p(cfg, "reports", "embeddings")
    write_json(res, out / "embedding_eval.json")
    show = [c for c in SHOW_COLS if c in q]
    md = ["# Similar applicants: worked example", "",
          f"Query: test applicant `{int(q.SK_ID_CURR.iloc[0])}` (defaulted). Top-5 nearest training applicants "
          f"by cosine similarity of {res['dim']}-d autoencoder embeddings (FAISS `IndexFlatIP`, {res['index_size']:,} vectors).", "",
          "| | similarity | " + " | ".join(show) + " |", "|---|---|" + "---|" * len(show),
          "| **query** | - | " + " | ".join(_fmt(q[c].iloc[0]) for c in show) + " |"]
    for r in nb.itertuples(index=False):
        d = r._asdict()
        md.append(f"| {d['SK_ID_CURR']} | {d['similarity']:.4f} | " + " | ".join(_fmt(d[c]) for c in show) + " |")
    md += ["", f"kNN default-rate ROC-AUC on the test split (k={k}): autoencoder **{ae_auc:.4f}** vs "
           f"PCA-{res['dim']} baseline {pca_auc:.4f}; at k=50: {by_k[50]['autoencoder']:.4f} vs {by_k[50]['pca_baseline']:.4f}. "
           "The embedding never saw the label, so this measures how much risk structure it captures on its own. "
           f"Embed + search latency: {latency_ms:.3f} ms per applicant.", ""]
    (out / "similar_applicants_example.md").write_text("\n".join(md), encoding="utf-8")
    log.info("kNN AUC autoencoder %.4f vs PCA %.4f (%s)", ae_auc, pca_auc, emb_dir(cfg))
    return res


def _fmt(v):
    if isinstance(v, float):
        return f"{v:,.3f}" if abs(v) < 100 else f"{v:,.0f}"
    return str(v)


if __name__ == "__main__":
    evaluate_embeddings()
