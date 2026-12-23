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


def _candidate_mask(n: int, candidates: np.ndarray | None) -> torch.Tensor | None:
    if candidates is None:
        return None
    mask = torch.ones(n, dtype=torch.bool)
    mask[torch.from_numpy(np.asarray(candidates))] = False
    return mask  # True = not a candidate


@torch.no_grad()
def evaluate_model(
    model: TwoTowerModel,
    split: Split,
    device: torch.device,
    batch_size: int = 1024,
    candidates: np.ndarray | None = None,
) -> dict[str, float]:
    """Rank each row's target among all items, or only among `candidates` if given."""
    model.eval()
    items = model.all_item_embeddings()
    not_cand = _candidate_mask(items.shape[0], candidates)
    ranks = []
    for s in range(0, len(split.users), batch_size):
        e = s + batch_size
        u = model.user_embedding(
            torch.from_numpy(split.users[s:e]).to(device),
            torch.from_numpy(split.hist[s:e]).to(device),
        )
        scores = (u @ items.T).cpu()
        if not_cand is not None:
            scores[:, not_cand] = float("-inf")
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


def evaluate_random(split: Split, candidates: np.ndarray, n_items: int, seed: int = 0) -> dict[str, float]:
    """Baseline: a random order of the candidates."""
    g = torch.Generator().manual_seed(seed)
    not_cand = _candidate_mask(n_items + 1, candidates)
    ranks = []
    for s in range(0, len(split.users), 1024):
        e = s + 1024
        scores = torch.rand(len(split.users[s:e]), n_items + 1, generator=g, dtype=torch.float64)
        scores[:, not_cand] = float("-inf")
        ranks.append(_ranks(scores, torch.from_numpy(split.targets[s:e]), split.seen[s:e]))
    return summarize(torch.cat(ranks))


@torch.no_grad()
def evaluate_cold_start(model: TwoTowerModel, cold: Split, held_out: np.ndarray, device: torch.device) -> dict:
    """How well are never-seen movies ranked for the users who watched them?

    Each held-out interaction is ranked among the held-out movies only (the
    question is "which of these new movies will this user pick?"). Compared:
      content_only - id embedding zeroed, vector from genres + year (the default)
      random_id    - the untrained id embedding left in (what happens without the mask)
      random       - a random order
    """
    n_items = model.item_year.shape[0] - 1
    out = {"held_out_movies": int(len(held_out)), "events": int(len(cold.targets))}
    out["content_only"] = evaluate_model(model, cold, device, candidates=held_out)
    known = model.item_id_known.clone()
    try:
        model.item_id_known[torch.from_numpy(held_out).to(known.device)] = True
        out["random_id"] = evaluate_model(model, cold, device, candidates=held_out)
    finally:
        model.item_id_known.copy_(known)
    out["random"] = evaluate_random(cold, held_out, n_items)
    return out
