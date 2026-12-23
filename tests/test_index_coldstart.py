"""Tests for the item index backends and for movies with no training data."""
import importlib.util
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch

from twotower.data import load_dataset
from twotower.index import ItemIndex
from twotower.model import TwoTowerModel
from twotower.synthetic import make_synthetic

ROOT = Path(__file__).resolve().parent.parent


def _vectors(n=300, d=16, seed=0):
    v = np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_numpy_index_basics():
    v = _vectors()
    ix = ItemIndex(v)
    top = ix.search(v[5], 5, exclude=[5])
    scores = v @ v[5]
    scores[[0, 5]] = -np.inf
    assert [i for i, _ in top] == list(np.argsort(-scores)[:5])
    assert ix.search(v[5], 0) == []
    assert len(ix.search(v[5], 10, exclude=range(1, 297))) == 3  # only 297, 298, 299 left


def test_faiss_refused_next_to_torch_on_macos():
    if sys.platform != "darwin":
        pytest.skip("the OpenMP clash guard only applies on macOS")
    with pytest.raises(RuntimeError, match="PyTorch"):
        ItemIndex(_vectors(), backend="faiss")


@pytest.mark.skipif(importlib.util.find_spec("faiss") is None, reason="faiss-cpu not installed")
def test_faiss_matches_numpy():
    # Run in a fresh process without torch: the pip wheels of both clash on macOS.
    code = textwrap.dedent(
        """
        import sys, numpy as np
        from twotower.index import ItemIndex
        assert "torch" not in sys.modules
        rng = np.random.default_rng(0)
        v = rng.normal(size=(500, 16)).astype(np.float32); v /= np.linalg.norm(v, axis=1, keepdims=True)
        a, b = ItemIndex(v, "numpy"), ItemIndex(v, "faiss")
        for q in range(1, 500):
            ex = rng.choice(500, 30, replace=False).tolist()
            ra, rb = a.search(v[q], 10, ex), b.search(v[q], 10, ex)
            assert [i for i, _ in ra] == [i for i, _ in rb], q
            assert max(abs(x[1] - y[1]) for x, y in zip(ra, rb)) < 1e-5
        print("ok")
        """
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr


def test_unknown_items_use_content_only():
    torch.manual_seed(0)
    m = TwoTowerModel(n_users=3, n_items=4).eval()
    m.item_genres[1:] = torch.tensor([[1, 0, 0, 0, 0, 0]] * 4)  # all four movies: same genre
    m.item_year[1:] = 5  # and same year bucket
    before = m.all_item_embeddings()
    assert not torch.allclose(before[3], before[4])  # different (random) id embeddings
    m.item_id_known[3:] = False
    after = m.all_item_embeddings()
    assert torch.allclose(after[3], after[4])  # content only: identical
    assert torch.allclose(after[1], before[1])  # known items unchanged


def test_hold_out_split_has_no_leakage(tmp_path):
    ds = load_dataset(make_synthetic(tmp_path / "d", n_users=80, n_movies=100), hold_out_frac=0.2, seed=3)
    held = ds.held_out_items
    assert len(held) == 20
    for split in (ds.train, ds.val, ds.test):
        assert not np.isin(split.targets, held).any()
        assert not np.isin(split.hist, held).any()
    assert ds.item_freq[held].sum() == 0
    assert np.isin(ds.cold.targets, held).all() and not np.isin(ds.cold.hist, held).any()
    # Every interaction with a held-out movie becomes one cold-start row.
    expected = sum(int(np.isin(s, held).sum()) for s in ds.sequences[1:])
    assert len(ds.cold.targets) == expected
