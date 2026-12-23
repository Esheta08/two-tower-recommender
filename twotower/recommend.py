"""Serve recommendations from a trained model.

    python -m twotower.recommend --user 42            # top movies for MovieLens user 42
    python -m twotower.recommend --similar-to "Toy Story"
"""
from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from .data import history_windows
from .index import ItemIndex
from .model import TwoTowerModel

NEW_USER = 0  # user index used for histories typed in by hand (see _set_up_new_user)
_TITLE = re.compile(r"^(?P<name>.*?)(?: \((?P<year>\d{4})\))?\s*$")
_ARTICLE = re.compile(r"^(?P<rest>.*), (?P<article>The|A|An|La|Le|Les|Il|Das|Der|Die|El|L')$")


def pretty_title(raw: str) -> tuple[str, int | None]:
    """'Godfather, The (1972)' -> ('The Godfather', 1972)."""
    m = _TITLE.match(raw)
    name, year = m.group("name"), m.group("year")
    # Some titles carry an alternative name in brackets: "Seven (Se7en) (1995)".
    head, _, tail = name.partition(" (")
    a = _ARTICLE.match(head)
    if a:
        head = f"{a.group('article')} {a.group('rest')}".replace("L' ", "L'")
    name = head + (f" ({tail}" if tail else "")
    return name, int(year) if year else None


class Recommender:
    def __init__(self, artifacts: str | Path = "artifacts"):
        artifacts = Path(artifacts)
        # weights_only=False: the checkpoint also holds our own metadata (lists, numpy arrays).
        ckpt = torch.load(artifacts / "model.pt", map_location="cpu", weights_only=False)
        self.config = ckpt["config"]
        self.model = TwoTowerModel(**self.config)
        self.meta = ckpt["meta"]
        state = dict(ckpt["state_dict"])
        # Checkpoints from before item_id_known existed: rebuild it from the
        # training part of each user's history (all but the last two items),
        # and recompute the item vectors so unseen movies use content only.
        self.upgraded = "item_id_known" not in state
        if self.upgraded:
            n = len(self.meta["titles"])
            train_items = [s[:-2] if len(s) >= 3 else s for s in self.meta["sequences"] if len(s)]
            counts = np.bincount(np.concatenate(train_items), minlength=n) if train_items else np.zeros(n)
            state["item_id_known"] = torch.from_numpy(counts > 0)
        self.model.load_state_dict(state)
        self.model.eval()
        if self.upgraded:
            vectors = self.model.all_item_embeddings().numpy()
        else:
            vectors = np.load(artifacts / "item_vectors.npy")
        self.index = ItemIndex(vectors)
        self.user_idx = {int(r): i for i, r in enumerate(self.meta["raw_user_ids"]) if i > 0}
        self.n_items = len(self.meta["titles"]) - 1
        seqs = [s for s in self.meta["sequences"] if len(s)]
        all_items = np.concatenate(seqs) if seqs else np.zeros(0, dtype=np.int64)
        self.popularity = np.bincount(all_items, minlength=self.n_items + 1)
        self._pretty = [pretty_title(t) for t in self.meta["titles"]]
        self._set_up_new_user()

    @torch.no_grad()
    def _set_up_new_user(self) -> None:
        """Make user index 0 a 'typical' user, for histories typed in by hand.

        Row 0 of the user-id table is never trained, so it is replaced with the
        average trained user embedding, and the demographics with the most common
        values. The history then carries the personal signal.
        """
        tower = self.model.user_tower
        tower.user_id.weight[NEW_USER] = tower.user_id.weight[1:].mean(0)
        for name in ("user_gender", "user_age", "user_occ"):
            buf = getattr(self.model, name)
            buf[NEW_USER] = torch.mode(buf[1:]).values

    # ---------- item lookups ----------

    def item_info(self, item: int, score: float | None = None) -> dict:
        title, year = self._pretty[item]
        info = {
            "id": int(item),
            "title": title,
            "year": year,
            "genres": [g for g in self.meta["genre_text"][item].split("|") if g],
            "ratings": int(self.popularity[item]),
        }
        if score is not None:
            info["score"] = round(float(score), 4)
        return info

    def describe(self, item: int) -> str:
        return f"{self.meta['titles'][item]}  [{self.meta['genre_text'][item]}]"

    def search(self, query: str, limit: int = 10) -> list[int]:
        """Items whose title contains every word of the query, best matches first."""
        q = query.lower().strip()
        words = q.split()
        if not words:
            return []
        hits = []
        for i in range(1, self.n_items + 1):
            pretty = self._pretty[i][0].lower()
            hay = self.meta["titles"][i].lower() + " " + pretty
            if all(w in hay for w in words):
                bare = re.sub(r"^(the|a|an) ", "", pretty)  # "exorcist" should find "The Exorcist" first
                rank = 0 if (pretty.startswith(q) or bare.startswith(q)) else 1
                hits.append((rank, -self.popularity[i], i))
        return [i for *_, i in sorted(hits)[:limit]]

    # ---------- recommendations ----------

    @torch.no_grad()
    def _recommend(self, user: int, items: Sequence[int], k: int) -> list[tuple[int, float]]:
        seq = np.asarray(items, dtype=np.int64)
        # History = the latest max_hist items, as if predicting the next one.
        hist = history_windows(np.append(seq, 0), self.meta["max_hist"])[-1].copy()
        vec = self.model.user_embedding(torch.tensor([user]), torch.from_numpy(hist)[None])
        return self.index.search(vec[0].numpy(), k, exclude=seq)

    def for_user(self, raw_user_id: int, k: int = 10) -> tuple[list[int], list[tuple[int, float]]]:
        """(the user's movies in time order, top-k unseen movies) for a MovieLens user."""
        if raw_user_id not in self.user_idx:
            raise KeyError(f"Unknown user {raw_user_id}")
        u = self.user_idx[raw_user_id]
        seq = [int(i) for i in self.meta["sequences"][u]]
        return seq, self._recommend(u, seq, k)

    def for_history(self, items: Sequence[int], k: int = 10) -> list[tuple[int, float]]:
        """Top-k movies for a new user who watched `items`, oldest first."""
        bad = [i for i in items if not 1 <= int(i) <= self.n_items]
        if bad:
            raise ValueError(f"Unknown movie ids: {bad}")
        return self._recommend(NEW_USER, [int(i) for i in items], k)

    def closest_to_items(self, items: Sequence[int], k: int = 10) -> list[tuple[int, float]]:
        """Item-to-item baseline: movies nearest the average of the picked movies' vectors.

        Needs no user tower, so it copes better than for_history() with very
        short histories, but it ignores order and recency.
        """
        items = [int(i) for i in items]
        if not items:
            return []
        if any(not 1 <= i <= self.n_items for i in items):
            raise ValueError("Unknown movie ids")
        q = self.index.vectors[items].mean(0)
        return self.index.search(q / max(float(np.linalg.norm(q)), 1e-8), k, exclude=items)

    def similar_to_item(self, item: int, k: int = 10) -> list[tuple[int, float]]:
        if not 1 <= item <= self.n_items:
            raise ValueError(f"Unknown movie id {item}")
        return self.index.search(self.index.vectors[item], k, exclude=[item])

    def similar_items(self, title_query: str, k: int = 10) -> tuple[int, list[tuple[int, float]]]:
        q = title_query.lower()
        matches = [i for i, t in enumerate(self.meta["titles"]) if i > 0 and q in t.lower()]
        if not matches:
            raise KeyError(f"No movie title contains {title_query!r}")
        item = matches[0]
        return item, self.similar_to_item(item, k)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--user", type=int, help="raw MovieLens user id")
    g.add_argument("--similar-to", help="part of a movie title")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--artifacts", default="artifacts")
    args = p.parse_args(argv)

    rec = Recommender(args.artifacts)
    try:
        if args.user is not None:
            seen, recs = rec.for_user(args.user, args.k)
            print(f"User {args.user} has rated {len(seen)} movies. Most recent:")
            for i in seen[-5:][::-1]:
                print("   ", rec.describe(i))
            print(f"\nTop {args.k} recommendations ({rec.index.backend} index):")
        else:
            item, recs = rec.similar_items(args.similar_to, args.k)
            print(f"Movies closest to {rec.describe(item)} in item-vector space:")
    except KeyError as e:
        raise SystemExit(e.args[0]) from None
    for rank, (i, score) in enumerate(recs, 1):
        print(f"{rank:3d}. {score:.3f}  {rec.describe(i)}")


if __name__ == "__main__":
    main()
