import copy

import numpy as np
import pytest

from crp.embeddings.autoencoder import Embedder, train_embeddings
from crp.embeddings.similar import SimilarApplicants
from crp.features.build import build_features


@pytest.fixture(scope="module")
def emb_cfg(synth_cfg):
    cfg = copy.deepcopy(synth_cfg)
    cfg["embeddings"].update(epochs=3, batch_size=128, dim=8, hidden=[16])
    build_features(cfg, force=True)
    train_embeddings(cfg)
    return cfg


def test_embeddings_are_unit_length_and_versioned(emb_cfg):
    e = Embedder(emb_cfg)
    sim = SimilarApplicants(emb_cfg, e)
    z = e.embed(sim.ref.head(20))
    assert z.shape == (20, 8)
    assert np.allclose(np.linalg.norm(z, axis=1), 1.0, atol=1e-5)
    assert e.manifest["embedding_version"] == emb_cfg["embeddings"]["version"]


def test_training_is_deterministic(emb_cfg):
    before = Embedder(emb_cfg).embed(SimilarApplicants(emb_cfg).ref.head(5))
    train_embeddings(emb_cfg)
    after = Embedder(emb_cfg).embed(SimilarApplicants(emb_cfg).ref.head(5))
    assert np.allclose(before, after, atol=1e-6)


def test_faiss_nearest_neighbour_of_indexed_applicant_is_itself(emb_cfg):
    sim = SimilarApplicants(emb_cfg)
    row = sim.ref.iloc[[7]]
    nb = sim.neighbours(row, k=3)
    assert nb.SK_ID_CURR.iloc[0] == row.SK_ID_CURR.iloc[0]
    assert nb.similarity.iloc[0] == pytest.approx(1.0, abs=1e-4)
    assert nb.similarity.is_monotonic_decreasing
