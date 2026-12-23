"""Train the two-tower model, keep the best epoch on validation, report test metrics.

    python -m twotower.train                      # MovieLens-1M in data/ml-1m
    python -m twotower.train --synthetic          # no download needed
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .data import load_dataset
from .evaluate import (
    evaluate_cold_start,
    evaluate_model,
    evaluate_new_users,
    evaluate_popularity,
    format_new_users,
)
from .model import HISTORY_ENCODERS, NEW_USER, TwoTowerModel, in_batch_softmax_loss
from .synthetic import make_synthetic


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # Apple-silicon GPU: ~4.7x faster than an M2 CPU for the transformer
        return torch.device("mps")
    return torch.device("cpu")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data/ml-1m")
    p.add_argument("--synthetic", action="store_true", help="generate and use a synthetic dataset")
    p.add_argument("--out", default="artifacts")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--emb-dim", type=int, default=64)
    p.add_argument("--hidden", type=int, nargs="+", default=[256, 128])
    p.add_argument("--out-dim", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--id-dropout", type=float, default=0.1)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--max-hist", type=int, default=20)
    p.add_argument(
        "--history-encoder", choices=HISTORY_ENCODERS, default="transformer",
        help="how the user tower summarises recent movies: average, GRU, or transformer",
    )
    p.add_argument("--no-logq", action="store_true", help="disable the logQ popularity correction")
    p.add_argument(
        "--hold-out-frac", type=float, default=0.0,
        help="cold-start test: hide this fraction of movies from training, then measure how they are ranked",
    )
    p.add_argument(
        "--user-dropout", type=float, default=0.1,
        help="fraction of training rows whose user is replaced by the 'unknown user' slot used for new users",
    )
    p.add_argument(
        "--short-hist-prob", type=float, default=0.3,
        help="fraction of training rows whose history is cut to its last 1..--short-hist-max movies",
    )
    p.add_argument("--short-hist-max", type=int, default=5)
    p.add_argument("--schedule", choices=("constant", "cosine"), default="constant",
                   help="learning rate: constant, or half an epoch of warm-up then cosine decay to zero")
    p.add_argument("--share-item-emb", action="store_true",
                   help="use one movie-id embedding table for both histories and the item tower")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def augment_batch(users: torch.Tensor, hist: torch.Tensor, args: argparse.Namespace):
    """Make some training rows look like new users, so the user tower learns to cope.

    - user dropout: the user becomes NEW_USER (no id, typical demographics)
    - short history: keep only the last k movies, k uniform in 1..short_hist_max
    Histories are left-padded, so cutting means zeroing the leftmost columns.
    """
    n = len(users)
    if args.user_dropout > 0:
        drop = torch.rand(n, device=users.device) < args.user_dropout
        users = users.masked_fill(drop, NEW_USER)
    if args.short_hist_prob > 0:
        T = hist.shape[1]
        cut_rows = torch.rand(n, device=hist.device) < args.short_hist_prob
        keep = torch.randint(1, args.short_hist_max + 1, (n,), device=hist.device)
        cols = torch.arange(T, device=hist.device)
        hist = hist.masked_fill(cut_rows.unsqueeze(1) & (cols.unsqueeze(0) < (T - keep).unsqueeze(1)), 0)
    return users, hist


def fmt(m: dict[str, float]) -> str:
    return "  ".join(f"{k}={v:.4f}" for k, v in m.items() if k in ("recall@10", "recall@50", "ndcg@10", "mrr", "later_recall@10"))


def main(argv=None) -> dict:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device(args.device)

    data_dir = make_synthetic("data/synthetic") if args.synthetic else Path(args.data_dir)
    if not (Path(data_dir) / "ratings.dat").exists():
        raise SystemExit(f"No ratings.dat in {data_dir}. Run: python scripts/download_movielens.py  (or pass --synthetic)")

    t0 = time.time()
    ds = load_dataset(data_dir, max_hist=args.max_hist, hold_out_frac=args.hold_out_frac, seed=args.seed)
    print(
        f"Loaded {data_dir}: {ds.n_users} users, {ds.n_items} items, "
        f"{len(ds.train.targets):,} train examples, {len(ds.val.targets)} val, {len(ds.test.targets)} test "
        f"({time.time() - t0:.1f}s), device={device}",
        flush=True,
    )

    config = dict(
        n_users=ds.n_users, n_items=ds.n_items, emb_dim=args.emb_dim, hidden=args.hidden,
        out_dim=args.out_dim, dropout=args.dropout, id_dropout=args.id_dropout, temperature=args.temperature,
        history_encoder=args.history_encoder, max_hist=args.max_hist, user_dropout=args.user_dropout,
        share_item_emb=args.share_item_emb,
    )
    model = TwoTowerModel(**config)
    model.set_features(ds)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    freq = torch.from_numpy(ds.item_freq).double()
    log_q = torch.log((freq / freq.sum()).clamp(min=1e-12)).float().to(device)
    if args.no_logq:
        log_q = torch.zeros_like(log_q)

    users = torch.from_numpy(ds.train.users).to(device)
    hist = torch.from_numpy(ds.train.hist).to(device)
    targets = torch.from_numpy(ds.train.targets).to(device)
    n = len(targets)

    steps_per_epoch = max(1, n // args.batch_size)
    total_steps, warmup = args.epochs * steps_per_epoch, max(1, steps_per_epoch // 2)

    def lr_scale(step: int) -> float:
        if args.schedule == "constant":
            return 1.0
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total_steps - warmup))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best_state, best_score, history = None, -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        perm = torch.randperm(n, device=device)
        total, steps = 0.0, 0
        for s in range(0, n - args.batch_size + 1, args.batch_size):  # drop the ragged last batch
            idx = perm[s : s + args.batch_size]
            u = model.user_embedding(*augment_batch(users[idx], hist[idx], args))
            v = model.item_embedding(targets[idx])
            loss = in_batch_softmax_loss(u, v, targets[idx], log_q, model.temperature)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.detach()  # .item() here would stall the GPU every step
            steps += 1
        total = float(total)
        val = evaluate_model(model, ds.val, device)
        history.append({"epoch": epoch, "loss": total / max(steps, 1), **val})
        print(f"epoch {epoch:2d}  loss={total / max(steps, 1):.4f}  val: {fmt(val)}  ({time.time() - t0:.1f}s)", flush=True)
        if val["recall@50"] > best_score:
            best_score = val["recall@50"]
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}

    model.load_state_dict(best_state)
    test = evaluate_model(model, ds.test, device)
    pop = evaluate_popularity(ds.item_freq, ds.test)
    print(f"\nTest  two-tower : {fmt(test)}")
    print(f"Test  popularity: {fmt(pop)}")
    new_users = evaluate_new_users(model, ds.test, ds.item_freq, device)
    print("\nNew users (no id, only their last n movies; blockbusters = share of top-10 from the 100 most-rated):")
    print(format_new_users(new_users))
    cold = None
    if ds.cold is not None:
        cold = evaluate_cold_start(model, ds.cold, ds.held_out_items, device)
        print(f"\nCold start: {cold['held_out_movies']} movies never seen in training, "
              f"{cold['events']:,} interactions, ranked among those movies only")
        for name in ("content_only", "random_id", "random"):
            print(f"  {name:13s}: {fmt(cold[name])}")

    # Precompute item vectors for serving, and save everything recommend.py needs.
    model.eval()
    item_vecs = model.all_item_embeddings().cpu().numpy().astype(np.float32)
    np.save(out / "item_vectors.npy", item_vecs)
    torch.save(
        {
            "config": config,
            "state_dict": best_state,
            "meta": {
                "max_hist": ds.max_hist,
                "titles": ds.titles,
                "genre_text": ds.genre_text,
                "raw_user_ids": ds.raw_user_ids,
                "sequences": ds.sequences,
            },
        },
        out / "model.pt",
    )
    metrics = {
        "data": str(data_dir), "args": vars(args), "history": history, "test": test, "test_popularity": pop,
        "new_users": {str(k): v for k, v in new_users.items()},
    }
    if cold is not None:
        metrics["cold_start"] = cold
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved model, item vectors and metrics to {out}/")
    return metrics


if __name__ == "__main__":
    main()
