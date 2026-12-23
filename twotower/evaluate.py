"""Ranking metrics against the full catalogue (no sampled negatives).

For each held-out (user, next item) pair we score every item, drop the ones the
user already interacted with, and find the rank of the true next item.
"""
from __future__ import annotations

import numpy as np
import torch

import torch.nn.functional as F

from .data import Split
from .model import NEW_USER, TwoTowerModel

KS = (10, 50, 100)


def _mask(scores: torch.Tensor, seen: list[np.ndarray]) -> torch.Tensor:
    """Copy of scores with the padding row and each row's seen items set to -inf."""
    scores = scores.clone()
    scores[:, 0] = float("-inf")  # padding row
    rows = np.repeat(np.arange(len(seen)), [len(s) for s in seen])
    cols = np.concatenate(seen).astype(np.int64) if len(rows) else np.zeros(0, dtype=np.int64)
    scores[torch.from_numpy(rows), torch.from_numpy(cols)] = float("-inf")
    return scores


def _ranks(scores: torch.Tensor, targets: torch.Tensor, seen: list[np.ndarray]) -> torch.Tensor:
    scores = _mask(scores, seen)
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


def _summarize_split(ranks: torch.Tensor, split: Split) -> dict[str, float]:
    """Metrics over all rows, plus later_* over rows whose target was rated
    strictly after the previous movie rather than in the same second."""
    out = summarize(ranks)
    if split.later is not None and split.later.any():
        sub = summarize(ranks[torch.from_numpy(split.later)], ks=(10, 50))
        out.update({f"later_{k}": v for k, v in sub.items()})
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
    return _summarize_split(torch.cat(ranks), split)


def evaluate_popularity(item_freq: np.ndarray, split: Split, seed: int = 0) -> dict[str, float]:
    """Baseline: recommend the most-watched items the user hasn't seen."""
    rng = np.random.default_rng(seed)
    base = torch.from_numpy(item_freq + rng.random(len(item_freq)) * 1e-3).double()  # tiny jitter breaks ties
    ranks = []
    for s in range(0, len(split.users), 1024):
        e = s + 1024
        scores = base.unsqueeze(0).expand(len(split.users[s:e]), -1)
        ranks.append(_ranks(scores, torch.from_numpy(split.targets[s:e]), split.seen[s:e]))
    return _summarize_split(torch.cat(ranks), split)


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


NEW_USER_LENGTHS = (1, 2, 3, 5, 10, 20)


@torch.no_grad()
def evaluate_new_users(
    model: TwoTowerModel,
    split: Split,
    item_freq: np.ndarray,
    device: torch.device,
    lengths=NEW_USER_LENGTHS,
    popular_top: int = 100,
    batch_size: int = 1024,
) -> dict:
    """Simulate brand-new users, like someone typing picks into the demo.

    For each test row the user becomes NEW_USER (no MovieLens id, typical
    demographics), only their n most recent movies are kept, and only those n
    movies are excluded from the ranking. Two methods are compared:
      two_tower        - the user tower reading the n movies
      closest_to_picks - the average of the n movies' item vectors
    Besides recall@10 and ndcg@10, blockbuster_share is the fraction of top-10
    slots taken by the `popular_top` most-rated movies: how much a method falls
    back to "everyone likes these".
    """
    model.eval()
    w = model.user_tower.user_id.weight
    saved = [w[NEW_USER].clone()] + [getattr(model, b)[NEW_USER].clone() for b in ("user_gender", "user_age", "user_occ")]
    model.set_up_new_user()
    try:
        items = model.all_item_embeddings()
        is_popular = torch.zeros(items.shape[0], dtype=torch.bool)
        is_popular[torch.from_numpy(np.argsort(-item_freq, kind="stable")[:popular_top])] = True
        T = split.hist.shape[1]
        out = {}
        for n in lengths:
            h = split.hist.astype(np.int64).copy()
            h[:, : max(T - n, 0)] = 0
            seen = [row[row > 0] for row in h]
            acc = {name: ([], []) for name in ("two_tower", "closest_to_picks")}
            for s in range(0, len(h), batch_size):
                hb = torch.from_numpy(h[s : s + batch_size]).to(device)
                u = model.user_embedding(torch.full((len(hb),), NEW_USER, device=device), hb)
                m = (hb > 0).unsqueeze(-1).to(items.dtype)
                q = F.normalize((items[hb] * m).sum(1) / m.sum(1).clamp(min=1.0), dim=-1)
                targets = torch.from_numpy(split.targets[s : s + batch_size])
                for name, vec in (("two_tower", u), ("closest_to_picks", q)):
                    scores = _mask((vec @ items.T).cpu(), seen[s : s + batch_size])
                    acc[name][0].append((scores > scores.gather(1, targets.unsqueeze(1))).sum(1))
                    acc[name][1].append(is_popular[scores.topk(10, dim=1).indices].double().mean(1))
            out[n] = {}
            for name, (ranks, shares) in acc.items():
                summary = summarize(torch.cat(ranks), ks=(10,))
                out[n][name] = {
                    "recall@10": summary["recall@10"],
                    "ndcg@10": summary["ndcg@10"],
                    "blockbuster_share": torch.cat(shares).mean().item(),
                }
        return out
    finally:
        w[NEW_USER] = saved[0]
        for b, v in zip(("user_gender", "user_age", "user_occ"), saved[1:]):
            getattr(model, b)[NEW_USER] = v


def format_new_users(res: dict) -> str:
    lines = ["  movies known |  two-tower R@10  blockbusters | vector-avg R@10  blockbusters"]
    for n, r in res.items():
        a, b = r["two_tower"], r["closest_to_picks"]
        lines.append(
            f"  {n:>12} |  {a['recall@10']:>13.4f}  {a['blockbuster_share']:>11.0%} |"
            f" {b['recall@10']:>15.4f}  {b['blockbuster_share']:>11.0%}"
        )
    return "\n".join(lines)
