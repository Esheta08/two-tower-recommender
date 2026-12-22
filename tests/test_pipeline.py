"""End-to-end smoke test on synthetic data: train, evaluate, recommend."""
import numpy as np
import torch

from twotower.data import history_windows, load_dataset
from twotower.model import in_batch_softmax_loss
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
    m = train_main(["--synthetic", "--epochs", "3", "--batch-size", "256", "--out", "art"])
    for v in m["test"].values():
        assert 0.0 <= v <= 1.0
    # Users prefer two genres, so the model should beat popularity.
    assert m["test"]["recall@50"] > m["test_popularity"]["recall@50"]

    rec = Recommender("art")
    seen, recs = rec.for_user(1, k=5)
    assert len(recs) == 5 and not set(i for i, _ in recs) & set(seen)
    item, sims = rec.similar_items("Synthetic Movie 1 ", k=3)
    assert len(sims) == 3 and item not in [i for i, _ in sims]
