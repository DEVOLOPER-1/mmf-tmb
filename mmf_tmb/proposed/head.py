"""Compact MLP regression head, trained full-batch. Torch is imported lazily."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HeadConfig:
    hidden: int = 64
    dropout: float = 0.2
    lr: float = 3e-4
    weight_decay: float = 1e-2


DEFAULT_HEAD = HeadConfig()
_HIDDEN_CHOICES = (16, 32, 64, 128, 256)


def decode(phi: np.ndarray) -> HeadConfig:
    """Map a unit-cube point to a head configuration. lr and weight decay are log-scaled."""
    phi = np.clip(np.asarray(phi, dtype=float), 0.0, 1.0)
    hidden = _HIDDEN_CHOICES[min(int(phi[0] * len(_HIDDEN_CHOICES)), len(_HIDDEN_CHOICES) - 1)]
    return HeadConfig(
        hidden=hidden,
        dropout=float(0.5 * phi[1]),
        lr=float(10 ** (-4 + 2 * phi[2])),  # 1e-4 .. 1e-2
        weight_decay=float(10 ** (-5 + 4 * phi[3])),  # 1e-5 .. 1e-1
    )


PHI_DIM = 4


def _device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fit_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_predict: list[np.ndarray],
    cfg: HeadConfig = DEFAULT_HEAD,
    *,
    val: tuple[np.ndarray, np.ndarray] | None = None,
    max_epochs: int = 400,
    patience: int = 40,
    eval_every: int = 5,
    seed: int = 0,
) -> list[np.ndarray]:
    """Train on (x_train, y_train), early-stop on `val`, return predictions for each array.

    Without `val`, 15% of the training rows are held out for early stopping.
    """
    import torch
    from torch import nn

    torch.manual_seed(seed)
    dev = _device()
    xt, yt = np.asarray(x_train, dtype=np.float32), np.asarray(y_train, dtype=np.float32)
    if val is None:
        order = np.random.default_rng(seed).permutation(len(xt))
        cut = max(1, int(0.15 * len(xt)))
        hold, fit = order[:cut], order[cut:]
        xv, yv, xt, yt = xt[hold], yt[hold], xt[fit], yt[fit]
    else:
        xv, yv = np.asarray(val[0], dtype=np.float32), np.asarray(val[1], dtype=np.float32)
    xt_t, yt_t = torch.from_numpy(xt).to(dev), torch.from_numpy(yt).to(dev)
    xv_t, yv_t = torch.from_numpy(xv).to(dev), torch.from_numpy(yv).to(dev)

    model = nn.Sequential(
        nn.Linear(xt.shape[1], cfg.hidden),
        nn.LayerNorm(cfg.hidden),
        nn.GELU(),
        nn.Dropout(cfg.dropout),
        nn.Linear(cfg.hidden, 1),
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.SmoothL1Loss()
    best, best_state, stale = float("inf"), None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        opt.zero_grad()
        loss_fn(model(xt_t).squeeze(-1), yt_t).backward()
        opt.step()
        if epoch % eval_every == 0:
            model.eval()
            with torch.no_grad():
                v = float(loss_fn(model(xv_t).squeeze(-1), yv_t))
            if v < best - 1e-6:
                best, stale = v, 0
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                stale += eval_every
                if stale >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    outs = []
    with torch.no_grad():
        for x in x_predict:
            xp = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(dev)
            outs.append(model(xp).squeeze(-1).cpu().numpy().astype(np.float64))
    return outs
