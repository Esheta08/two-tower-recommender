"""Ranking metrics against the full catalogue (no sampled negatives).

For each held-out (user, next item) pair we score every item, drop the ones the
user already interacted with, and find the rank of the true next item.
"""
from __future__ import annotations

import numpy as np
import torch

from .data import Split
from .model import TwoTowerModel

KS = (10, 50, 100)


def _ranks(scores: torch.Tensor, targets: torch.Tensor, seen: list[np.ndarray]) -> torch.Tensor:
    scores = scores.clone()
    scores[:, 0] = float("-inf")  # padding row
    rows = np.repeat(np.arange(len(seen)), [len(s) for s in seen])
    cols = np.concatenate(seen) if len(rows) else np.zeros(0, dtype=np.int64)
    scores[torch.from_numpy(rows), torch.from_numpy(cols)] = float("-inf")
    target_scores = scores.gather(1, targets.unsqueeze(1))
    return (scores > target_scores).sum(1)  # 0-based rank of the true item


def summarize(ranks: torch.Tensor, ks=KS) -> dict[str, float]:
    r = ranks.double()
    out = {}
    for k in ks:
        hit = r < k
        out[f"recall@{k}"] = hit.double().mean().item()
        out[f"ndcg@{k}"] = torch.where(hit, 1.0 / torch.log2(r + 2), torch.zeros_like(r)).mean().item()
    out["mrr"] = (1.0 / (r + 1)).mean().item()
    return out


@torch.no_grad()
def evaluate_model(model: TwoTowerModel, split: Split, device: torch.device, batch_size: int = 1024) -> dict[str, float]:
    model.eval()
    items = model.all_item_embeddings()
    ranks = []
    for s in range(0, len(split.users), batch_size):
        e = s + batch_size
        u = model.user_embedding(
            torch.from_numpy(split.users[s:e]).to(device),
            torch.from_numpy(split.hist[s:e]).to(device),
        )
        scores = (u @ items.T).cpu()
        ranks.append(_ranks(scores, torch.from_numpy(split.targets[s:e]), split.seen[s:e]))
    return summarize(torch.cat(ranks))


def evaluate_popularity(item_freq: np.ndarray, split: Split, seed: int = 0) -> dict[str, float]:
    """Baseline: recommend the most-watched items the user hasn't seen."""
    rng = np.random.default_rng(seed)
    base = torch.from_numpy(item_freq + rng.random(len(item_freq)) * 1e-3).double()  # tiny jitter breaks ties
    ranks = []
    for s in range(0, len(split.users), 1024):
        e = s + 1024
        scores = base.unsqueeze(0).expand(len(split.users[s:e]), -1)
        ranks.append(_ranks(scores, torch.from_numpy(split.targets[s:e]), split.seen[s:e]))
    return summarize(torch.cat(ranks))
