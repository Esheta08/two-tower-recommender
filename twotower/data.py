"""Load MovieLens-1M (or the synthetic stand-in), build features, and split by time.

Every user's ratings are sorted by timestamp. MovieLens users often rate many
movies within the same second (53% of ratings share a timestamp with the one
before), so ties are put in a fixed random order. Sorting them by movie id, or
any other id-based rule, would leak: the held-out last item would always have
the highest id of its group. The last interaction is the test
target, the second-to-last is the validation target, and everything before
that becomes training examples of the form (user, recent history, next item).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

GENRES = [
    "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
    "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]
TIE_SEED = 12345  # order of same-second ratings; fixed so every run sees the same split
GENRE_TO_ID = {g: i + 1 for i, g in enumerate(GENRES)}  # 0 is padding
AGE_CODES = [1, 18, 25, 35, 45, 50, 56]
N_OCCUPATIONS = 21
MAX_GENRES = 6
YEAR_MIN, YEAR_BUCKET, N_YEAR_BUCKETS = 1915, 5, 20  # bucket 0 = unknown year


@dataclass
class Split:
    users: np.ndarray  # (N,) user index
    hist: np.ndarray  # (N, max_hist) item indices of earlier interactions, left-padded with 0
    targets: np.ndarray  # (N,) item index to predict
    seen: list[np.ndarray] | None = None  # per row: items to exclude when ranking (eval only)
    later: np.ndarray | None = None  # per row: target rated strictly after the previous item (eval only)


@dataclass
class Dataset:
    n_users: int
    n_items: int
    max_hist: int
    # Feature tables, indexed by user/item index. Row 0 is padding.
    user_gender: np.ndarray
    user_age: np.ndarray
    user_occ: np.ndarray
    item_genres: np.ndarray  # (n_items + 1, MAX_GENRES)
    item_year: np.ndarray
    # Lookup tables for humans.
    titles: list[str]
    genre_text: list[str]
    raw_user_ids: np.ndarray
    sequences: list[np.ndarray]  # each user's items in time order
    train: Split
    val: Split
    test: Split
    item_freq: np.ndarray  # how often each item is a training target
    # Cold-start evaluation (only when load_dataset(hold_out_frac=...) > 0):
    held_out_items: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    cold: Split | None = None  # interactions with held-out items; rank them among held-out items


def _read(path: Path, names: list[str]) -> pd.DataFrame:
    return pd.read_csv(path, sep="::", engine="python", names=names, encoding="latin-1")


def year_bucket(years: pd.Series) -> np.ndarray:
    b = ((years - YEAR_MIN) // YEAR_BUCKET + 1).clip(1, N_YEAR_BUCKETS - 1)
    return b.fillna(0).astype(np.int64).to_numpy()


def history_windows(seq: np.ndarray, max_hist: int) -> np.ndarray:
    """Row i holds the (up to) max_hist items before seq[i], left-padded with 0."""
    padded = np.concatenate([np.zeros(max_hist, dtype=seq.dtype), seq])
    return sliding_window_view(padded, max_hist)[: len(seq)]


def load_dataset(
    data_dir: str | Path,
    max_hist: int = 20,
    hold_out_frac: float = 0.0,
    seed: int = 0,
    max_cold_events: int = 20_000,
) -> Dataset:
    """Load and split the data.

    hold_out_frac > 0 picks that fraction of rated movies at random and removes
    them from training, validation and test entirely, including from every
    history. Their interactions become `ds.cold`: each row is (user, the
    non-held-out movies they watched before it, the held-out movie), for
    measuring how well the model ranks movies it has never seen.
    """
    data_dir = Path(data_dir)
    ratings = _read(data_dir / "ratings.dat", ["user", "movie", "rating", "ts"])
    users = _read(data_dir / "users.dat", ["user", "gender", "age", "occ", "zip"])
    movies = _read(data_dir / "movies.dat", ["movie", "title", "genres"])

    users = users.sort_values("user").reset_index(drop=True)
    movies = movies.sort_values("movie").reset_index(drop=True)
    n_users, n_items = len(users), len(movies)
    user_to_idx = {u: i + 1 for i, u in enumerate(users.user)}
    movie_to_idx = {m: i + 1 for i, m in enumerate(movies.movie)}

    # --- user features ---
    user_gender = np.zeros(n_users + 1, dtype=np.int64)
    user_age = np.zeros(n_users + 1, dtype=np.int64)
    user_occ = np.zeros(n_users + 1, dtype=np.int64)
    user_gender[1:] = (users.gender == "M").astype(np.int64)
    user_age[1:] = users.age.map({a: i for i, a in enumerate(AGE_CODES)}).fillna(0).astype(np.int64)
    user_occ[1:] = users.occ.clip(0, N_OCCUPATIONS - 1).astype(np.int64)

    # --- item features ---
    item_genres = np.zeros((n_items + 1, MAX_GENRES), dtype=np.int64)
    for i, g in enumerate(movies.genres, start=1):
        ids = [GENRE_TO_ID[x] for x in str(g).split("|") if x in GENRE_TO_ID][:MAX_GENRES]
        item_genres[i, : len(ids)] = ids
    years = pd.to_numeric(movies.title.str.extract(r"\((\d{4})\)\s*$")[0], errors="coerce")
    item_year = np.zeros(n_items + 1, dtype=np.int64)
    item_year[1:] = year_bucket(years)

    # --- per-user sequences in time order ---
    ratings["u"] = ratings.user.map(user_to_idx)
    ratings["i"] = ratings.movie.map(movie_to_idx)
    ratings = ratings.dropna(subset=["u", "i"]).astype({"u": np.int64, "i": np.int64})
    ratings["tie"] = np.random.default_rng(TIE_SEED).random(len(ratings))
    ratings = ratings.sort_values(["u", "ts", "tie"], kind="stable")
    u_arr, i_arr, ts_arr = ratings.u.to_numpy(), ratings.i.to_numpy(), ratings.ts.to_numpy()
    bounds = np.flatnonzero(np.diff(u_arr)) + 1
    sequences: list[np.ndarray] = [np.zeros(0, dtype=np.int64) for _ in range(n_users + 1)]
    times: list[np.ndarray] = [np.zeros(0, dtype=np.int64) for _ in range(n_users + 1)]
    for chunk_u, chunk_i, chunk_t in zip(np.split(u_arr, bounds), np.split(i_arr, bounds), np.split(ts_arr, bounds)):
        if len(chunk_u):
            sequences[chunk_u[0]] = chunk_i
            times[chunk_u[0]] = chunk_t

    # --- optional cold-start hold-out ---
    held_out = np.zeros(0, dtype=np.int64)
    is_cold = np.zeros(n_items + 1, dtype=bool)
    split_seqs, split_times = sequences, times
    if hold_out_frac > 0:
        rng = np.random.default_rng(seed)
        rated = np.flatnonzero(np.bincount(i_arr, minlength=n_items + 1)[1:]) + 1
        held_out = np.sort(rng.choice(rated, size=max(1, round(hold_out_frac * len(rated))), replace=False))
        is_cold[held_out] = True
        split_seqs = [s[~is_cold[s]] for s in sequences]
        split_times = [t[~is_cold[s]] for s, t in zip(sequences, times)]

    # --- leave-last-out split ---
    tr_u, tr_h, tr_t = [], [], []
    ev = {"val": ([], [], [], [], []), "test": ([], [], [], [], [])}
    for u in range(1, n_users + 1):
        s = split_seqs[u]
        L = len(s)
        if L == 0:
            continue
        w = history_windows(s, max_hist)
        n_train = L - 2 if L >= 3 else L
        tr_u.append(np.full(n_train, u, dtype=np.int64))
        tr_h.append(w[:n_train])
        tr_t.append(s[:n_train])
        if L >= 3:
            for name, pos in (("val", L - 2), ("test", L - 1)):
                eu, eh, et, es, el = ev[name]
                el.append(split_times[u][pos] > split_times[u][pos - 1])
                eu.append(u)
                eh.append(w[pos])
                et.append(s[pos])
                es.append(s[:pos])

    train = Split(
        users=np.concatenate(tr_u),
        hist=np.concatenate(tr_h).astype(np.int32),
        targets=np.concatenate(tr_t),
    )

    def make_eval(name: str) -> Split:
        eu, eh, et, es, el = ev[name]
        return Split(
            np.array(eu, dtype=np.int64), np.stack(eh).astype(np.int32), np.array(et, dtype=np.int64), es,
            np.array(el, dtype=bool),
        )

    cold = None
    if held_out.size:
        cu, ch, ct, cs = [], [], [], []
        for u in range(1, n_users + 1):
            s = sequences[u]
            mask = is_cold[s]
            if not mask.any():
                continue
            warm = s[~mask]
            w = history_windows(np.append(warm, 0), max_hist)  # row c: the last warm items before warm[c]
            warm_before = np.cumsum(~mask) - (~mask)  # warm items before each position
            for p in np.flatnonzero(mask):
                cu.append(u)
                ch.append(w[warm_before[p]])
                ct.append(s[p])
                cs.append(s[:p][mask[:p]])  # earlier held-out movies: already seen, so excluded
        keep = np.arange(len(cu))
        if len(keep) > max_cold_events:
            keep = np.sort(np.random.default_rng(seed + 1).choice(len(cu), max_cold_events, replace=False))
        cold = Split(
            np.array(cu, dtype=np.int64)[keep],
            np.stack(ch).astype(np.int32)[keep],
            np.array(ct, dtype=np.int64)[keep],
            [cs[i] for i in keep],
        )

    return Dataset(
        n_users=n_users,
        n_items=n_items,
        max_hist=max_hist,
        user_gender=user_gender,
        user_age=user_age,
        user_occ=user_occ,
        item_genres=item_genres,
        item_year=item_year,
        titles=["<pad>"] + movies.title.tolist(),
        genre_text=[""] + movies.genres.astype(str).tolist(),
        raw_user_ids=np.concatenate([[0], users.user.to_numpy()]),
        sequences=sequences,
        train=train,
        val=make_eval("val"),
        test=make_eval("test"),
        item_freq=np.bincount(train.targets, minlength=n_items + 1),
        held_out_items=held_out,
        cold=cold,
    )
