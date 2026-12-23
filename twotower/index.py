"""Nearest-neighbour search over precomputed item vectors.

Two exact backends that return the same results:

- "numpy" (default): a dot product against every item. About 1 ms per query
  for this catalogue, so nothing faster is needed here.
- "faiss": faiss.IndexFlatIP (pip install faiss-cpu). For millions of items,
  swap in an approximate index such as faiss.IndexHNSWFlat.

macOS warning: the pip wheels of PyTorch and faiss-cpu each bundle their own
OpenMP library, and loading both in one process aborts it ("OMP: Error #15").
So FAISS is imported only when backend="faiss" is asked for, and this module
refuses that backend once PyTorch is loaded on macOS. Use it in a process that
does not import torch (a separate search service fed with item_vectors.npy),
or install PyTorch and FAISS from conda-forge, which share one OpenMP.
"""
from __future__ import annotations

import sys
from collections.abc import Iterable

import numpy as np

BACKENDS = ("numpy", "faiss")


def _load_faiss():
    if sys.platform == "darwin" and "torch" in sys.modules:
        raise RuntimeError(
            "FAISS cannot share a process with PyTorch on macOS (both pip wheels bundle OpenMP). "
            "Use backend='numpy' here, or run FAISS in a process that does not import torch."
        )
    try:
        import faiss  # type: ignore
    except ImportError:
        raise ImportError("FAISS is not installed: pip install faiss-cpu") from None
    return faiss


class ItemIndex:
    def __init__(self, vectors: np.ndarray, backend: str = "numpy"):
        """vectors: (n_items + 1, d) float32, L2-normalised; row 0 is padding and never returned."""
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}")
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.backend = backend
        if backend == "faiss":
            faiss = _load_faiss()
            self.index = faiss.IndexFlatIP(self.vectors.shape[1])
            self.index.add(self.vectors)

    def search(self, query: np.ndarray, k: int, exclude: Iterable[int] = ()) -> list[tuple[int, float]]:
        """Top-k (item index, score) pairs by dot product, skipping padding and `exclude`."""
        query = np.asarray(query, dtype=np.float32).reshape(1, -1)
        skip = set(int(i) for i in exclude) | {0}
        if self.backend == "faiss":
            n = min(len(self.vectors), k + len(skip))
            scores, ids = self.index.search(query, n)
            pairs = [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0 and int(i) not in skip]
            return pairs[:k]
        scores = self.vectors @ query[0]
        scores[list(skip)] = -np.inf
        k = min(k, len(scores) - len(skip))
        if k <= 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top]
