"""Tests for new-user training (augmentation), the unknown-user slot, and the new-user evaluation."""
import argparse

import numpy as np
import torch

from twotower.data import load_dataset
from twotower.evaluate import NEW_USER_LENGTHS, evaluate_new_users
from twotower.model import NEW_USER, TwoTowerModel
from twotower.synthetic import make_synthetic
from twotower.train import augment_batch


def _args(**kw):
    base = dict(user_dropout=0.0, short_hist_prob=0.0, short_hist_max=5)
    return argparse.Namespace(**{**base, **kw})


def test_augment_off_changes_nothing():
    users = torch.arange(1, 9)
    hist = torch.arange(1, 8 * 20 + 1).reshape(8, 20)
    u, h = augment_batch(users, hist, _args())
    assert torch.equal(u, users) and torch.equal(h, hist)


def test_augment_short_history_keeps_latest_movies():
    torch.manual_seed(0)
    hist = torch.arange(1, 4000 * 20 + 1).reshape(4000, 20)
    _, h = augment_batch(torch.ones(4000, dtype=torch.long), hist, _args(short_hist_prob=0.5, short_hist_max=5))
    kept = (h > 0).sum(1)
    cut = kept < 20
    assert 0.45 < cut.float().mean() < 0.55
    assert kept[cut].min() >= 1 and kept[cut].max() <= 5
    # What survives is the right-hand (most recent) part, unchanged.
    for row in torch.nonzero(cut).flatten()[:50]:
        k = int(kept[row])
        assert torch.equal(h[row, -k:], hist[row, -k:]) and (h[row, :-k] == 0).all()


def test_augment_user_dropout():
    torch.manual_seed(0)
    users = torch.arange(1, 10001)
    u, _ = augment_batch(users, torch.ones(10000, 20, dtype=torch.long), _args(user_dropout=0.2))
    dropped = u == NEW_USER
    assert 0.17 < dropped.float().mean() < 0.23
    assert torch.equal(u[~dropped], users[~dropped])


def test_set_up_new_user(tmp_path):
    ds = load_dataset(make_synthetic(tmp_path / "d", n_users=60, n_movies=80))
    for user_dropout in (0.0, 0.1):
        torch.manual_seed(0)
        m = TwoTowerModel(ds.n_users, ds.n_items, user_dropout=user_dropout)
        m.set_features(ds)
        for b in ("user_gender", "user_age", "user_occ"):  # typical demographics from the start
            buf = getattr(m, b)
            assert buf[NEW_USER] == torch.mode(buf[1:]).values
        w = m.user_tower.user_id.weight
        row0 = w[NEW_USER].clone()
        m.set_up_new_user()
        if user_dropout == 0:  # never trained: replaced by the average user
            assert torch.allclose(w[NEW_USER], w[1:].mean(0))
        else:  # trained "unknown user": left alone
            assert torch.equal(w[NEW_USER], row0)


def test_evaluate_new_users_shape_and_restore(tmp_path):
    ds = load_dataset(make_synthetic(tmp_path / "d", n_users=60, n_movies=80))
    torch.manual_seed(0)
    m = TwoTowerModel(ds.n_users, ds.n_items)
    m.set_features(ds)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    res = evaluate_new_users(m, ds.test, ds.item_freq, torch.device("cpu"))
    assert list(res) == list(NEW_USER_LENGTHS)
    for r in res.values():
        for method in ("two_tower", "closest_to_picks"):
            for v in r[method].values():
                assert 0.0 <= v <= 1.0
    after = m.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)  # evaluation leaves the model unchanged
    assert np.isfinite(res[1]["closest_to_picks"]["recall@10"])
