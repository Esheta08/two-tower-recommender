"""Nearest-neighbour search over precomputed item vectors.

Uses FAISS when it is installed (pip install faiss-cpu). Otherwise falls back
to an exact NumPy dot product, which is plenty fast for a few thousand items.
For millions of items, swap IndexFlatIP for an approximate index such as
faiss.IndexHNSWFlat or IndexIVFFlat.
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np

try:
    import faiss  # type: ignore
except ImportError:
    faiss = None


class ItemIndex:
    def __init__(self, vectors: np.ndarray):
        """vectors: (n_items + 1, d) float32, L2-normalised; row 0 is padding and never returned."""
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.backend = "numpy"
        if faiss is not None:
            self.index = faiss.IndexFlatIP(self.vectors.shape[1])
            self.index.add(self.vectors)
            self.backend = "faiss"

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
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top]
