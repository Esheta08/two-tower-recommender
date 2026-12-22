"""Write a small synthetic dataset in MovieLens-1M format.

Each user prefers two genres and mostly picks movies from them, so a model that
learns from history and genres should beat a popularity baseline. Used for
smoke tests and for running the pipeline without downloading anything.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .data import AGE_CODES, GENRES, N_OCCUPATIONS


def make_synthetic(out_dir: str | Path, n_users: int = 600, n_movies: int = 500, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    n_g = len(GENRES)
    movie_genres = [rng.choice(n_g, size=rng.integers(1, 4), replace=False) for _ in range(n_movies)]
    popularity = 1.0 / np.arange(1, n_movies + 1) ** 0.7
    rng.shuffle(popularity)

    with open(out / "movies.dat", "w", encoding="latin-1") as f:
        for m, gs in enumerate(movie_genres, start=1):
            year = rng.integers(1950, 2001)
            f.write(f"{m}::Synthetic Movie {m} ({year})::{'|'.join(GENRES[g] for g in gs)}\n")

    with open(out / "users.dat", "w") as f:
        for u in range(1, n_users + 1):
            f.write(f"{u}::{rng.choice(['M', 'F'])}::{rng.choice(AGE_CODES)}::{rng.integers(N_OCCUPATIONS)}::00000\n")

    with open(out / "ratings.dat", "w") as f:
        for u in range(1, n_users + 1):
            fav = set(rng.choice(n_g, size=2, replace=False).tolist())
            affinity = np.array([len(fav & set(gs.tolist())) for gs in movie_genres], dtype=float)
            p = popularity * np.exp(2.5 * affinity)
            p /= p.sum()
            n = int(rng.integers(20, 80))
            picks = rng.choice(n_movies, size=n, replace=False, p=p) + 1
            ts = np.sort(rng.integers(956_703_932, 1_046_454_590, size=n))
            for m, t in zip(picks, ts):
                f.write(f"{u}::{m}::{rng.integers(1, 6)}::{t}\n")
    return out
