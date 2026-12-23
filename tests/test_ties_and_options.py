"""Tests for same-second ratings and for the training options added with them."""
import numpy as np
import pytest
import torch

from twotower.data import load_dataset
from twotower.evaluate import evaluate_popularity
from twotower.model import TwoTowerModel
from twotower.synthetic import make_synthetic
from twotower.train import main as train_main


def _with_timestamps(d, fn):
    """Rewrite the timestamps in a dataset folder with fn(position within user)."""
    pos, lines = {}, []
    for line in (d / "ratings.dat").read_text().splitlines():
        u, m, r, _ = line.split("::")
        pos[u] = pos.get(u, -1) + 1
        lines.append(f"{u}::{m}::{r}::{fn(pos[u])}")
    (d / "ratings.dat").write_text("\n".join(lines) + "\n")


def test_tied_ratings_do_not_leak_item_order(tmp_path):
    d = make_synthetic(tmp_path / "d", n_users=600, n_movies=200)
    _with_timestamps(d, lambda p: 1000)  # every rating in the same second
    ds = load_dataset(d)
    for split in (ds.val, ds.test):
        higher = (split.targets > split.hist[:, -1]).mean()
        assert 0.4 < higher < 0.6  # was 1.0 when ties were sorted by movie id
        assert not split.later.any()
    again = load_dataset(d)
    assert np.array_equal(ds.test.targets, again.test.targets)  # random, but the same every time


def test_later_marks_strictly_later_targets(tmp_path):
    d = make_synthetic(tmp_path / "d", n_users=50, n_movies=100)
    ds = load_dataset(d)
    _with_timestamps(d, lambda p: 1000 + p)
    distinct = load_dataset(d)
    assert distinct.test.later.all() and distinct.val.later.all()
    m = evaluate_popularity(distinct.item_freq, distinct.test)
    assert m["later_recall@10"] == pytest.approx(m["recall@10"])
    assert len(ds.test.later) == len(ds.test.targets)


def test_shared_item_embedding_survives_save_and_load():
    a = TwoTowerModel(5, 7, share_item_emb=True, history_encoder="transformer")
    assert a.user_tower.history.weight is a.item_tower.item_id.weight
    b = TwoTowerModel(5, 7, share_item_emb=True, history_encoder="transformer")
    b.load_state_dict(a.state_dict())
    hist = torch.zeros(1, 20, dtype=torch.long)
    hist[0, -2:] = torch.tensor([3, 4])
    u = torch.tensor([1])
    assert torch.allclose(a.eval().user_embedding(u, hist), b.eval().user_embedding(u, hist))


def test_cosine_schedule_trains(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = train_main(["--synthetic", "--epochs", "2", "--batch-size", "256", "--out", "art", "--history-encoder", "mean",
                    "--schedule", "cosine", "--share-item-emb"])
    assert m["history"][-1]["loss"] < m["history"][0]["loss"]
