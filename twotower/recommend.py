"""Serve recommendations from a trained model.

    python -m twotower.recommend --user 42            # top movies for MovieLens user 42
    python -m twotower.recommend --similar-to "Toy Story"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .data import history_windows
from .index import ItemIndex
from .model import TwoTowerModel


class Recommender:
    def __init__(self, artifacts: str | Path = "artifacts"):
        artifacts = Path(artifacts)
        # weights_only=False: the checkpoint also holds our own metadata (lists, numpy arrays).
        ckpt = torch.load(artifacts / "model.pt", map_location="cpu", weights_only=False)
        self.model = TwoTowerModel(**ckpt["config"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.meta = ckpt["meta"]
        self.index = ItemIndex(np.load(artifacts / "item_vectors.npy"))
        self.user_idx = {int(r): i for i, r in enumerate(self.meta["raw_user_ids"]) if i > 0}

    def describe(self, item: int) -> str:
        return f"{self.meta['titles'][item]}  [{self.meta['genre_text'][item]}]"

    @torch.no_grad()
    def for_user(self, raw_user_id: int, k: int = 10) -> tuple[list[int], list[tuple[int, float]]]:
        if raw_user_id not in self.user_idx:
            raise SystemExit(f"Unknown user {raw_user_id}")
        u = self.user_idx[raw_user_id]
        seq = np.asarray(self.meta["sequences"][u])
        # History = the user's latest max_hist items (as if predicting the next one).
        hist = history_windows(np.append(seq, 0), self.meta["max_hist"])[-1]
        vec = self.model.user_embedding(torch.tensor([u]), torch.from_numpy(hist.astype(np.int64))[None])
        return seq.tolist(), self.index.search(vec[0].numpy(), k, exclude=seq)

    def similar_items(self, title_query: str, k: int = 10) -> tuple[int, list[tuple[int, float]]]:
        q = title_query.lower()
        matches = [i for i, t in enumerate(self.meta["titles"]) if i > 0 and q in t.lower()]
        if not matches:
            raise SystemExit(f"No movie title contains {title_query!r}")
        item = matches[0]
        return item, self.index.search(self.index.vectors[item], k, exclude=[item])


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--user", type=int, help="raw MovieLens user id")
    g.add_argument("--similar-to", help="part of a movie title")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--artifacts", default="artifacts")
    args = p.parse_args(argv)

    rec = Recommender(args.artifacts)
    if args.user is not None:
        seen, recs = rec.for_user(args.user, args.k)
        print(f"User {args.user} has rated {len(seen)} movies. Most recent:")
        for i in seen[-5:][::-1]:
            print("   ", rec.describe(i))
        print(f"\nTop {args.k} recommendations ({rec.index.backend} index):")
    else:
        item, recs = rec.similar_items(args.similar_to, args.k)
        print(f"Movies closest to {rec.describe(item)} in item-vector space:")
    for rank, (i, score) in enumerate(recs, 1):
        print(f"{rank:3d}. {score:.3f}  {rec.describe(i)}")


if __name__ == "__main__":
    main()
