"""Compact MLP regression head: single-model, GPU-batched (`torch.bmm`), and L2-SP transfer.

Torch is imported lazily so lightweight utilities can import `HeadConfig` / `decode` without
loading CUDA.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class HeadConfig:
    hidden: int = 64
    dropout: float = 0.2
    lr: float = 3e-4
    weight_decay: float = 1e-2
    alpha_hover: float = 1.0
    l2sp_lambda: float = 0.0
    loss: str = "huber"
    huber_delta: float = 1.0


DEFAULT_HEAD = HeadConfig()
DEFAULT_L2SP_LAMBDA = 1e-2
_HIDDEN_CHOICES = (16, 32, 64, 128, 256)

PHI_DIM = 4
PHI_DIM_HOVER = 5


def phi_dim(has_hovernet: bool = False) -> int:
    return PHI_DIM_HOVER if has_hovernet else PHI_DIM


def _manual_loss(pred, target, loss: str, huber_delta: float):
    import torch

    residual = pred - target
    if loss == "huber":
        abs_residual = residual.abs()
        return torch.where(
            abs_residual < huber_delta,
            0.5 * residual.square(),
            huber_delta * (abs_residual - 0.5 * huber_delta),
        )
    if loss == "mse":
        return residual.square()
    raise ValueError(f"Unknown loss: {loss}")


def decode(phi: np.ndarray, has_hovernet: bool = False) -> HeadConfig:
    """Map a unit-cube point to the active head search bounds."""
    phi = np.clip(np.asarray(phi, dtype=float), 0.0, 1.0)
    hidden = _HIDDEN_CHOICES[min(4, int(phi[0] * 5))]
    alpha_hover = 1.0
    if has_hovernet and len(phi) >= 5:
        alpha_hover = float(10.0 ** (-1.0 + phi[4] * 2.0))
    return HeadConfig(
        hidden=hidden,
        dropout=float(0.05 + phi[1] * 0.65),
        lr=float(10.0 ** (-4.5 + phi[2] * 2.5)),
        weight_decay=float(10.0 ** (-7.0 + phi[3] * 7.0)),
        alpha_hover=alpha_hover,
    )


def encode(cfg: HeadConfig, has_hovernet: bool = False) -> np.ndarray:
    """Inverse of `decode`: map a HeadConfig into [0, 1]^d for warm-starting search."""
    diffs = [abs(cfg.hidden - h) for h in _HIDDEN_CHOICES]
    h_idx = int(np.argmin(diffs))
    p0 = (h_idx + 0.5) / len(_HIDDEN_CHOICES)
    p1 = float(np.clip((cfg.dropout - 0.05) / 0.65, 0.0, 1.0))
    p2 = float(np.clip((np.log10(max(cfg.lr, 1e-300)) + 4.5) / 2.5, 0.0, 1.0))
    p3 = float(np.clip((np.log10(max(cfg.weight_decay, 1e-300)) + 7.0) / 7.0, 0.0, 1.0))
    if has_hovernet:
        p4 = float(np.clip((np.log10(max(cfg.alpha_hover, 1e-300)) + 1.0) / 2.0, 0.0, 1.0))
        return np.array([p0, p1, p2, p3, p4], dtype=float)
    return np.array([p0, p1, p2, p3], dtype=float)


def transfer_stage2_config(
    cfg: HeadConfig, *, l2sp_lambda: float = DEFAULT_L2SP_LAMBDA
) -> HeadConfig:
    """Return the head configuration actually applied during L2-SP fine-tuning."""
    return replace(cfg, lr=cfg.lr * 0.5, l2sp_lambda=l2sp_lambda)


def _device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_mlp(in_dim: int, cfg: HeadConfig):
    from torch import nn

    return nn.Sequential(
        nn.Linear(in_dim, cfg.hidden),
        nn.LayerNorm(cfg.hidden),
        nn.GELU(),
        nn.Dropout(cfg.dropout),
        nn.Linear(cfg.hidden, 1),
    )


def _internal_val_split(y: np.ndarray, seed: int, frac: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """Stratified 85/15 split inside training rows for early stopping."""
    n = len(y)
    rng = np.random.default_rng(seed)
    cut = max(1, int(round(frac * n)))
    if n < 8:
        order = rng.permutation(n)
        return order[cut:], order[:cut]
    hi = y >= np.median(y)
    idx_hi = rng.permutation(np.flatnonzero(hi))
    idx_lo = rng.permutation(np.flatnonzero(~hi))
    c_hi = max(1, int(round(frac * len(idx_hi)))) if len(idx_hi) > 1 else 0
    c_lo = max(1, int(round(frac * len(idx_lo)))) if len(idx_lo) > 1 else 0
    hold = np.concatenate([idx_hi[:c_hi], idx_lo[:c_lo]])
    fit = np.concatenate([idx_hi[c_hi:], idx_lo[c_lo:]])
    if len(hold) == 0 or len(fit) == 0:
        order = rng.permutation(n)
        return order[cut:], order[:cut]
    return fit, hold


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
    on_epoch: Callable[[int, float, float], None] | None = None,
    l2sp_anchor: dict[str, np.ndarray] | None = None,
    l2sp_lambda: float | None = None,
    return_model: bool = False,
):
    """Train on (x_train, y_train), early-stop on `val`, return predictions for each array.

    Without `val`, a stratified 15% of `x_train` is held out for early stopping so external
    and validation-role rows stay untouched during cross-validation.
    """
    import torch
    from torch import nn

    torch.manual_seed(seed)
    dev = _device()
    xt = np.asarray(x_train, dtype=np.float32)
    yt = np.asarray(y_train, dtype=np.float32)
    if val is None:
        fit_idx, hold_idx = _internal_val_split(yt, seed)
        xv, yv, xt, yt = xt[hold_idx], yt[hold_idx], xt[fit_idx], yt[fit_idx]
    else:
        xv = np.asarray(val[0], dtype=np.float32)
        yv = np.asarray(val[1], dtype=np.float32)

    xt_t, yt_t = torch.from_numpy(xt).to(dev), torch.from_numpy(yt).to(dev)
    xv_t, yv_t = torch.from_numpy(xv).to(dev), torch.from_numpy(yv).to(dev)

    model = _build_mlp(xt.shape[1], cfg).to(dev)
    anchor_t: dict[str, torch.Tensor] | None = None
    lam = cfg.l2sp_lambda if l2sp_lambda is None else float(l2sp_lambda)
    if l2sp_anchor is not None:
        state = model.state_dict()
        loaded = {
            k: torch.as_tensor(v, dtype=state[k].dtype, device=dev)
            for k, v in l2sp_anchor.items()
            if k in state and tuple(v.shape) == tuple(state[k].shape)
        }
        if len(loaded) == len(state):
            model.load_state_dict(loaded)
        if lam > 0.0:
            anchor_t = {k: t.detach().clone() for k, t in loaded.items()}

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.loss == "huber":
        loss_fn = nn.HuberLoss(delta=cfg.huber_delta)
    elif cfg.loss == "mse":
        loss_fn = nn.MSELoss()
    else:
        raise ValueError(f"Unknown loss: {cfg.loss}")
    best, best_state, stale = float("inf"), None, 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(xt_t).squeeze(-1), yt_t)
        if anchor_t is not None and lam > 0.0:
            reg = sum(
                (p - anchor_t[name]).pow(2).sum()
                for name, p in model.named_parameters()
                if name in anchor_t
            )
            loss = loss + 0.5 * lam * reg
        loss.backward()
        opt.step()

        if epoch % eval_every == 0 or epoch == max_epochs:
            model.eval()
            with torch.no_grad():
                v = float(loss_fn(model(xv_t).squeeze(-1), yv_t))
            if on_epoch is not None:
                on_epoch(epoch, float(loss.detach()), v)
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
    if return_model:
        return outs, model.cpu()
    return outs


def _pad_stack(arrays: list[np.ndarray], fill: float = 0.0):
    max_n = max(len(a) for a in arrays)
    if arrays[0].ndim == 1:
        out = np.full((len(arrays), max_n), fill, dtype=np.float32)
        valid = np.zeros((len(arrays), max_n), dtype=np.float32)
        for i, a in enumerate(arrays):
            out[i, : len(a)] = a
            valid[i, : len(a)] = 1.0
        return out, valid
    d = arrays[0].shape[1]
    out = np.full((len(arrays), max_n, d), fill, dtype=np.float32)
    valid = np.zeros((len(arrays), max_n), dtype=np.float32)
    for i, a in enumerate(arrays):
        out[i, : len(a), :] = a
        valid[i, : len(a)] = 1.0
    return out, valid


def fit_predict_batched(
    x_fit_list: list[np.ndarray],
    y_fit_list: list[np.ndarray],
    x_es_list: list[np.ndarray],
    y_es_list: list[np.ndarray],
    x_val_list: list[np.ndarray],
    masks: np.ndarray,
    cfgs: list[HeadConfig],
    *,
    max_epochs: int = 120,
    patience: int = 30,
    eval_every: int = 5,
    seed: int = 0,
    hovernet_slice: slice | None = None,
) -> list[list[np.ndarray]]:
    """Train `len(masks) * len(x_fit_list)` compact MLPs simultaneously via `torch.bmm`.

    Groups candidates by `cfg.hidden` so all members sharing a hidden width run in one batched
    forward/backward pass with per-member `lr`, `weight_decay`, `dropout`, `alpha_hover`, and
    per-member early stopping. Returns `[n_candidates][n_folds]` predictions on `x_val_list`.
    """
    import torch
    import torch.nn.functional as F

    n_cand = len(masks)
    n_folds = len(x_fit_list)
    if n_cand == 0:
        return []
    dev = _device()

    xf_pad, vf_pad = _pad_stack(x_fit_list)
    yf_pad, _ = _pad_stack(y_fit_list)
    xe_pad, ve_pad = _pad_stack(x_es_list)
    ye_pad, _ = _pad_stack(y_es_list)
    xv_pad, _ = _pad_stack(x_val_list)
    val_lens = [len(a) for a in x_val_list]
    d = xf_pad.shape[2]

    xf_k = torch.from_numpy(xf_pad).to(dev)  # [K, N_f, D]
    vf_k = torch.from_numpy(vf_pad).to(dev)  # [K, N_f]
    yf_k = torch.from_numpy(yf_pad).to(dev)  # [K, N_f]
    xe_k = torch.from_numpy(xe_pad).to(dev)  # [K, N_e, D]
    ve_k = torch.from_numpy(ve_pad).to(dev)  # [K, N_e]
    ye_k = torch.from_numpy(ye_pad).to(dev)  # [K, N_e]
    xv_k = torch.from_numpy(xv_pad).to(dev)  # [K, N_v, D]

    vf_sum = vf_k.sum(dim=1).clamp_min(1.0)
    ve_sum = ve_k.sum(dim=1).clamp_min(1.0)

    results: list[list[np.ndarray]] = [[] for _ in range(n_cand)]

    # Group candidate indices by hidden width so torch.bmm shapes match cleanly.
    by_hidden: dict[int, list[int]] = {}
    for ci, cfg in enumerate(cfgs):
        by_hidden.setdefault(cfg.hidden, []).append(ci)

    for hidden, c_indices in by_hidden.items():
        m_grp = len(c_indices)
        b_size = m_grp * n_folds

        fold_ids = torch.arange(n_folds, device=dev).repeat(m_grp)
        xf = xf_k[fold_ids]  # [B, N_f, D]
        vf = vf_k[fold_ids]  # [B, N_f]
        yf = yf_k[fold_ids]  # [B, N_f]
        xe = xe_k[fold_ids]  # [B, N_e, D]
        ve = ve_k[fold_ids]  # [B, N_e]
        ye = ye_k[fold_ids]  # [B, N_e]
        xv = xv_k[fold_ids]  # [B, N_v, D]
        vf_denom = vf_sum[fold_ids]
        ve_denom = ve_sum[fold_ids]

        mask_np = np.asarray(masks[c_indices], dtype=np.float32)  # [M, D]
        if hovernet_slice is not None:
            alphas = np.array([cfgs[ci].alpha_hover for ci in c_indices], dtype=np.float32)
            mask_np = mask_np.copy()
            mask_np[:, hovernet_slice] *= alphas[:, None]
        mask_b = torch.from_numpy(np.repeat(mask_np, n_folds, axis=0)).to(dev).unsqueeze(1)  # [B, 1, D]

        lrs = torch.tensor([cfgs[ci].lr for ci in c_indices], dtype=torch.float32, device=dev)
        wds = torch.tensor([cfgs[ci].weight_decay for ci in c_indices], dtype=torch.float32, device=dev)
        drops = torch.tensor([cfgs[ci].dropout for ci in c_indices], dtype=torch.float32, device=dev)
        lr_b = lrs.repeat_interleave(n_folds)
        wd_b = wds.repeat_interleave(n_folds)
        drop_b = drops.repeat_interleave(n_folds)

        # Match nn.Linear(k_selected, hidden) init scale per member.
        k_sel = (mask_b.squeeze(1) != 0).float().sum(dim=1).clamp_min(1.0)  # [B]
        bound1 = (1.0 / torch.sqrt(k_sel)).view(b_size, 1, 1)
        bound2 = float(1.0 / np.sqrt(hidden))

        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)
        w1 = (torch.rand((b_size, d, hidden), generator=gen, device=dev) * 2.0 - 1.0) * bound1
        b1 = (torch.rand((b_size, 1, hidden), generator=gen, device=dev) * 2.0 - 1.0) * bound1
        ln_w = torch.ones((b_size, 1, hidden), device=dev)
        ln_b = torch.zeros((b_size, 1, hidden), device=dev)
        w2 = (torch.rand((b_size, hidden, 1), generator=gen, device=dev) * 2.0 - 1.0) * bound2
        b2 = (torch.rand((b_size, 1, 1), generator=gen, device=dev) * 2.0 - 1.0) * bound2

        params = [w1, b1, ln_w, ln_b, w2, b2]
        decay_flags = [True, False, False, False, True, False]
        for p in params:
            p.requires_grad_(True)

        m_states = [torch.zeros_like(p) for p in params]
        v_states = [torch.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        def _forward(
            x_in,
            training: bool,
            *,
            _mask_b=mask_b,
            _w1=w1,
            _b1=b1,
            _ln_w=ln_w,
            _ln_b=ln_b,
            _w2=w2,
            _b2=b2,
            _drop_b=drop_b,
            _b_size=b_size,
            _gen=gen,
        ):
            xm = x_in * _mask_b
            h = torch.bmm(xm, _w1) + _b1
            mean = h.mean(dim=-1, keepdim=True)
            var = h.var(dim=-1, unbiased=False, keepdim=True)
            h = (h - mean) / torch.sqrt(var + 1e-5)
            h = h * _ln_w + _ln_b
            h = F.gelu(h)
            if training and float(_drop_b.max()) > 0.0:
                keep_p = (1.0 - _drop_b).view(_b_size, 1, 1).clamp_min(1e-6)
                dmask = (torch.rand(h.shape, generator=_gen, device=dev) < keep_p).float()
                h = h * dmask / keep_p
            return (torch.bmm(h, _w2) + _b2).squeeze(-1)

        best_loss = torch.full((b_size,), float("inf"), device=dev)
        stale = torch.zeros((b_size,), dtype=torch.int32, device=dev)
        best_preds = torch.zeros((b_size, xv.shape[1]), device=dev)

        for epoch in range(1, max_epochs + 1):
            pred_f = _forward(xf, training=True)
            elem_f = _manual_loss(
                pred_f, yf, cfgs[c_indices[0]].loss, cfgs[c_indices[0]].huber_delta
            ) * vf
            loss_per = elem_f.sum(dim=1) / vf_denom
            total_loss = loss_per.sum()
            grads = torch.autograd.grad(total_loss, params)

            bc1 = 1.0 - beta1**epoch
            bc2 = 1.0 - beta2**epoch
            with torch.no_grad():
                for p, g, ms, vs, do_decay in zip(params, grads, m_states, v_states, decay_flags, strict=True):
                    lr_v = lr_b.view(b_size, *([1] * (p.ndim - 1)))
                    if do_decay:
                        wd_v = wd_b.view(b_size, *([1] * (p.ndim - 1)))
                        p.mul_(1.0 - lr_v * wd_v)
                    ms.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    vs.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    step_sz = lr_v / bc1
                    denom = (vs / bc2).sqrt().add_(eps)
                    p.sub_(step_sz * ms / denom)

            if epoch % eval_every == 0 or epoch == max_epochs:
                with torch.no_grad():
                    active = stale < patience
                    pred_e = _forward(xe, training=False)
                    elem_e = _manual_loss(
                        pred_e, ye, cfgs[c_indices[0]].loss, cfgs[c_indices[0]].huber_delta
                    ) * ve
                    es_loss = elem_e.sum(dim=1) / ve_denom
                    improved = active & (es_loss < (best_loss - 1e-6))
                    if improved.any():
                        pred_v = _forward(xv, training=False)
                        best_loss = torch.where(improved, es_loss, best_loss)
                        best_preds[improved] = pred_v[improved]
                        stale = torch.where(
                            improved,
                            torch.zeros_like(stale),
                            torch.where(active, stale + eval_every, stale),
                        )
                    else:
                        stale = torch.where(active, stale + eval_every, stale)
                    if (stale >= patience).all():
                        break

        preds_np = best_preds.detach().cpu().numpy().astype(np.float64)
        for local_i, ci in enumerate(c_indices):
            fold_outs = []
            for k in range(n_folds):
                row = local_i * n_folds + k
                fold_outs.append(preds_np[row, : val_lens[k]].copy())
            results[ci] = fold_outs

    return results


def _organ_center(x: np.ndarray, y: np.ndarray, cohort: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xc = np.asarray(x, dtype=np.float64).copy()
    yc = np.asarray(y, dtype=np.float64).copy()
    for c in np.unique(cohort):
        idx = cohort == c
        if idx.sum() >= 2:
            xc[idx] -= xc[idx].mean(axis=0, keepdims=True)
            yc[idx] -= yc[idx].mean()
    return xc, yc


def fit_predict_transfer(
    x_train: np.ndarray,
    y_train: np.ndarray,
    cohort_train: np.ndarray,
    x_predict: list[np.ndarray],
    cfg: HeadConfig = DEFAULT_HEAD,
    *,
    val: tuple[np.ndarray, np.ndarray] | None = None,
    target_cohort: str = "TCGA-UCEC",
    l2sp_lambda: float = DEFAULT_L2SP_LAMBDA,
    max_epochs: int = 400,
    patience: int = 40,
    eval_every: int = 5,
    seed: int = 0,
    on_epoch: Callable[[int, float, float], None] | None = None,
    return_model: bool = False,
):
    """Multi-organ shortcut-resistant transfer arm (organ-centered warm-start + L2-SP onto UCEC).

    Stage 1 trains on per-organ centered targets across all training organs so the representation
    learns within-organ TMB gradients rather than organ identity. Stage 2 fine-tunes onto
    `target_cohort` rows (TCGA-UCEC) with L2-SP regularization toward Stage 1 weights. No cohort
    metadata is ever required at test time.
    """
    xt = np.asarray(x_train, dtype=np.float32)
    yt = np.asarray(y_train, dtype=np.float64)
    cohorts = np.asarray(cohort_train, dtype=str)

    # Stage 1: pan-organ within-cohort training (remove organ-mean offset from target).
    _, yc = _organ_center(xt, yt, cohorts)
    target_mask = cohorts == target_cohort
    global_offset = float(yt[target_mask].mean()) if target_mask.any() else float(yt.mean())
    y_stage1 = (yc + global_offset).astype(np.float32)

    _, stage1_model = fit_predict(
        xt,
        y_stage1,
        [],
        cfg,
        val=None,
        max_epochs=max(60, max_epochs // 2),
        patience=patience,
        eval_every=eval_every,
        seed=seed,
        return_model=True,
    )
    anchor = {k: v.detach().cpu().numpy() for k, v in stage1_model.state_dict().items()}

    # Stage 2: L2-SP fine-tuning on target_cohort (when enough rows exist), else full training set.
    if int(target_mask.sum()) >= 10:
        xt2, yt2 = xt[target_mask], yt[target_mask].astype(np.float32)
    else:
        xt2, yt2 = xt, yt.astype(np.float32)

    stage2_cfg = transfer_stage2_config(cfg, l2sp_lambda=l2sp_lambda)
    return fit_predict(
        xt2,
        yt2,
        x_predict,
        stage2_cfg,
        val=val,
        max_epochs=max_epochs,
        patience=patience,
        eval_every=eval_every,
        seed=seed + 1000,
        on_epoch=on_epoch,
        l2sp_anchor=anchor,
        l2sp_lambda=l2sp_lambda,
        return_model=return_model,
    )
