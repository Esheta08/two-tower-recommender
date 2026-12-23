"""The two towers, the combined model, and the training loss."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence

from .data import AGE_CODES, GENRES, MAX_GENRES, N_OCCUPATIONS, N_YEAR_BUCKETS, Dataset


NEW_USER = 0  # user index for someone with no MovieLens id (a hand-made history)


def mlp(in_dim: int, hidden: list[int], out_dim: int, dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


def masked_mean(emb: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Average embeddings over the non-padding (id > 0) positions."""
    mask = (ids > 0).unsqueeze(-1).to(emb.dtype)
    return (emb * mask).sum(1) / mask.sum(1).clamp(min=1.0)


class MeanHistory(nn.Module):
    """Order-free: the average of the history item embeddings."""

    def forward(self, emb: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        return masked_mean(emb, ids)


class GRUHistory(nn.Module):
    """Reads the history oldest-to-newest and returns the final hidden state."""

    def __init__(self, dim: int):
        super().__init__()
        self.gru = nn.GRU(dim, dim, batch_first=True)

    def forward(self, emb: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        lengths = (ids > 0).sum(1)
        T = ids.shape[1]
        # Histories are left-padded. Rotate each row so its items start at
        # position 0, then pack so the GRU never steps over padding.
        idx = (torch.arange(T, device=ids.device) + (T - lengths).unsqueeze(1)) % T
        emb = emb.gather(1, idx.unsqueeze(-1).expand(-1, -1, emb.shape[-1]))
        packed = pack_padded_sequence(emb, lengths.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)
        return h[-1] * (lengths > 0).unsqueeze(1).to(emb.dtype)  # empty history -> zeros


class TransformerHistory(nn.Module):
    """Self-attention over the history; returns the output at the newest item."""

    def __init__(self, dim: int, max_hist: int, n_layers: int = 2, n_heads: int = 2, dropout: float = 0.1):
        super().__init__()
        # Position p in a left-padded window means "max_hist - p items ago", so
        # these learn recency rather than absolute position in the user's life.
        self.pos = nn.Embedding(max_hist, dim)
        layer = nn.TransformerEncoderLayer(dim, n_heads, 2 * dim, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)

    def forward(self, emb: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        T = ids.shape[1]
        pad = ids == 0
        empty = pad.all(1)
        pad = pad.clone()
        pad[empty, -1] = False  # a fully masked row would give NaNs
        h = self.encoder(emb + self.pos(torch.arange(T, device=ids.device)), src_key_padding_mask=pad)
        return h[:, -1].masked_fill(empty.unsqueeze(1), 0.0)


HISTORY_ENCODERS = ("mean", "gru", "transformer")


class UserTower(nn.Module):
    """User id + demographics + an encoding of recently watched items -> user vector."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        emb_dim: int,
        hidden: list[int],
        out_dim: int,
        dropout: float,
        history_encoder: str = "mean",
        max_hist: int = 20,
    ):
        super().__init__()
        self.user_id = nn.Embedding(n_users + 1, emb_dim)
        self.gender = nn.Embedding(2, 8)
        self.age = nn.Embedding(len(AGE_CODES), 8)
        self.occ = nn.Embedding(N_OCCUPATIONS, 8)
        self.history = nn.Embedding(n_items + 1, emb_dim, padding_idx=0)
        if history_encoder == "mean":
            self.history_encoder = MeanHistory()
        elif history_encoder == "gru":
            self.history_encoder = GRUHistory(emb_dim)
        elif history_encoder == "transformer":
            self.history_encoder = TransformerHistory(emb_dim, max_hist, dropout=dropout)
        else:
            raise ValueError(f"history_encoder must be one of {HISTORY_ENCODERS}, got {history_encoder!r}")
        self.net = mlp(2 * emb_dim + 24, hidden, out_dim, dropout)

    def forward(self, user_ids, gender, age, occ, hist):
        x = torch.cat(
            [
                self.user_id(user_ids),
                self.gender(gender),
                self.age(age),
                self.occ(occ),
                self.history_encoder(self.history(hist), hist),
            ],
            dim=-1,
        )
        return F.normalize(self.net(x), dim=-1)


class ItemTower(nn.Module):
    """Item id + genres + release-year bucket -> item vector.

    ID dropout: during training the id embedding is zeroed for a fraction of
    rows, so the tower also learns to place items from content features alone.
    At serving time, items with no training data get the same zeroed id
    embedding (`id_known` False), so their vectors come from genres and year
    instead of an untrained, random id embedding.
    """

    def __init__(self, n_items: int, emb_dim: int, hidden: list[int], out_dim: int, dropout: float, id_dropout: float):
        super().__init__()
        self.item_id = nn.Embedding(n_items + 1, emb_dim)
        self.genre = nn.Embedding(len(GENRES) + 1, 16, padding_idx=0)
        self.year = nn.Embedding(N_YEAR_BUCKETS, 8)
        self.id_dropout = id_dropout
        self.net = mlp(emb_dim + 24, hidden, out_dim, dropout)

    def forward(self, item_ids, genres, year, id_known=None):
        id_e = self.item_id(item_ids)
        if id_known is not None:
            id_e = id_e * id_known.unsqueeze(1).to(id_e.dtype)
        if self.training and self.id_dropout > 0:
            keep = (torch.rand(id_e.shape[0], 1, device=id_e.device) >= self.id_dropout).to(id_e.dtype)
            id_e = id_e * keep
        x = torch.cat([id_e, masked_mean(self.genre(genres), genres), self.year(year)], dim=-1)
        return F.normalize(self.net(x), dim=-1)


class TwoTowerModel(nn.Module):
    """Holds both towers plus the feature tables, so callers pass only ids."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        emb_dim: int = 64,
        hidden: list[int] | None = None,
        out_dim: int = 64,
        dropout: float = 0.1,
        id_dropout: float = 0.1,
        temperature: float = 0.05,
        history_encoder: str = "mean",
        max_hist: int = 20,
        user_dropout: float = 0.0,
        share_item_emb: bool = False,
    ):
        super().__init__()
        hidden = list(hidden or [256, 128])
        self.temperature = temperature
        # Fraction of training rows whose user was replaced by NEW_USER (row 0).
        # Above 0, row 0 is a trained "unknown user"; at 0 it is never trained.
        self.user_dropout = user_dropout
        self.user_tower = UserTower(n_users, n_items, emb_dim, hidden, out_dim, dropout, history_encoder, max_hist)
        self.item_tower = ItemTower(n_items, emb_dim, hidden, out_dim, dropout, id_dropout)
        if share_item_emb:  # one id table for "movie in a history" and "movie to recommend"
            self.user_tower.history = self.item_tower.item_id
        self.register_buffer("user_gender", torch.zeros(n_users + 1, dtype=torch.long))
        self.register_buffer("user_age", torch.zeros(n_users + 1, dtype=torch.long))
        self.register_buffer("user_occ", torch.zeros(n_users + 1, dtype=torch.long))
        self.register_buffer("item_genres", torch.zeros(n_items + 1, MAX_GENRES, dtype=torch.long))
        self.register_buffer("item_year", torch.zeros(n_items + 1, dtype=torch.long))
        # Which items had training data. Items without it are embedded from content only.
        self.register_buffer("item_id_known", torch.ones(n_items + 1, dtype=torch.bool))

    def set_features(self, ds: Dataset) -> None:
        for name in ("user_gender", "user_age", "user_occ", "item_genres", "item_year"):
            getattr(self, name).copy_(torch.from_numpy(getattr(ds, name)))
        self.item_id_known.copy_(torch.from_numpy(ds.item_freq > 0))
        self._typical_demographics()

    @torch.no_grad()
    def _typical_demographics(self) -> None:
        """Give NEW_USER (row 0) the most common gender, age and occupation."""
        for name in ("user_gender", "user_age", "user_occ"):
            buf = getattr(self, name)
            buf[NEW_USER] = torch.mode(buf[1:].cpu()).values.to(buf.device)

    @torch.no_grad()
    def set_up_new_user(self) -> None:
        """Make NEW_USER usable for someone with no MovieLens id.

        With user dropout in training, row 0 is already a trained "unknown user".
        Without it, row 0 was never trained, so it is replaced by the average
        user embedding. Either way the demographics are the most common ones.
        """
        if self.user_dropout == 0:
            w = self.user_tower.user_id.weight
            w[NEW_USER] = w[1:].mean(0)
        self._typical_demographics()

    def user_embedding(self, user_ids: torch.Tensor, hist: torch.Tensor) -> torch.Tensor:
        hist = hist.long()
        return self.user_tower(user_ids, self.user_gender[user_ids], self.user_age[user_ids], self.user_occ[user_ids], hist)

    def item_embedding(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self.item_tower(
            item_ids, self.item_genres[item_ids], self.item_year[item_ids], self.item_id_known[item_ids]
        )

    @torch.no_grad()
    def all_item_embeddings(self, batch_size: int = 8192) -> torch.Tensor:
        """Vectors for every item index (row 0 is padding; callers must ignore it)."""
        n = self.item_year.shape[0]
        ids = torch.arange(n, device=self.item_year.device)
        return torch.cat([self.item_embedding(ids[s : s + batch_size]) for s in range(0, n, batch_size)])


def in_batch_softmax_loss(
    u: torch.Tensor, v: torch.Tensor, item_ids: torch.Tensor, log_q: torch.Tensor, temperature: float
) -> torch.Tensor:
    """Sampled softmax where each row's positive is its own item and the other
    items in the batch are negatives.

    log_q: log of each item's sampling probability. Popular items show up as
    in-batch negatives more often, so subtracting log_q (the logQ correction)
    stops the model from simply learning to push popular items down.
    """
    logits = u @ v.T / temperature - log_q[item_ids].unsqueeze(0)
    # The same item can appear twice in a batch; don't count it as a negative for itself.
    same = item_ids.unsqueeze(0) == item_ids.unsqueeze(1)
    same.fill_diagonal_(False)
    logits = logits.masked_fill(same, float("-inf"))
    labels = torch.arange(len(u), device=u.device)
    return F.cross_entropy(logits, labels)
