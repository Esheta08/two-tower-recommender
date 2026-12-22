"""End-to-end smoke test on synthetic data: train, evaluate, recommend."""
import numpy as np
import torch

from twotower.data import history_windows, load_dataset
import pytest

from twotower.model import GRUHistory, MeanHistory, TransformerHistory, in_batch_softmax_loss
from twotower.recommend import Recommender
from twotower.synthetic import make_synthetic
from twotower.train import main as train_main


def test_history_windows():
    w = history_windows(np.array([5, 6, 7]), 2)
    assert w.tolist() == [[0, 0], [0, 5], [5, 6]]


def test_split_has_no_leakage(tmp_path):
    ds = load_dataset(make_synthetic(tmp_path / "d", n_users=50, n_movies=80))
    for row, u in enumerate(ds.test.users):
        seq = ds.sequences[u]
        assert ds.test.targets[row] == seq[-1]
        assert ds.val.targets[row] == seq[-2]
    # No training example targets a user's val or test item at the val/test position.
    assert len(ds.train.targets) == sum(len(s) - 2 for s in ds.sequences[1:])


def test_loss_ignores_duplicate_items():
    u = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    ids = torch.tensor([1, 2, 1, 3])
    loss = in_batch_softmax_loss(u, u, ids, torch.zeros(5), 0.1)
    assert torch.isfinite(loss)


def test_train_and_recommend(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = train_main(["--synthetic", "--epochs", "3", "--batch-size", "256", "--out", "art", "--history-encoder", "mean"])
    for v in m["test"].values():
        assert 0.0 <= v <= 1.0
    # Users prefer two genres, so the model should beat popularity.
    assert m["test"]["recall@50"] > m["test_popularity"]["recall@50"]

    rec = Recommender("art")
    seen, recs = rec.for_user(1, k=5)
    assert len(recs) == 5 and not set(i for i, _ in recs) & set(seen)
    item, sims = rec.similar_items("Synthetic Movie 1 ", k=3)
    assert len(sims) == 3 and item not in [i for i, _ in sims]


def _encode(enc, rows, dim=8, n_items=10):
    torch.manual_seed(0)
    table = torch.nn.Embedding(n_items, dim, padding_idx=0)
    ids = torch.tensor(rows)
    enc.eval()
    with torch.no_grad():
        return enc(table(ids), ids)


@pytest.mark.parametrize("make", [lambda: GRUHistory(8), lambda: TransformerHistory(8, max_hist=4, dropout=0.0)])
def test_sequence_encoders_use_order(make):
    torch.manual_seed(1)
    enc = make()
    out = _encode(enc, [[0, 1, 2, 3], [0, 3, 2, 1], [0, 0, 0, 0]])
    assert torch.isfinite(out).all()
    assert not torch.allclose(out[0], out[1])  # same items, different order
    assert torch.equal(out[2], torch.zeros(8))  # empty history


def test_mean_encoder_ignores_order():
    out = _encode(MeanHistory(), [[0, 1, 2, 3], [0, 3, 2, 1]])
    assert torch.allclose(out[0], out[1])


def test_gru_ignores_left_padding():
    torch.manual_seed(1)
    enc = GRUHistory(8)
    a = _encode(enc, [[0, 0, 4, 5]])
    b = _encode(enc, [[4, 5]])
    assert torch.allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("encoder", ["gru", "transformer"])
def test_train_with_sequence_encoder(tmp_path, monkeypatch, encoder):
    monkeypatch.chdir(tmp_path)
    m = train_main(["--synthetic", "--epochs", "2", "--batch-size", "256", "--out", "art", "--history-encoder", encoder])
    assert 0.0 <= m["test"]["recall@50"] <= 1.0
    seen, recs = Recommender("art").for_user(1, k=5)
    assert len(recs) == 5
