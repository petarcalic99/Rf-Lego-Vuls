"""Differentiable copies of the detection pipeline for Step 4 white-box attacks.

Raw frame (B, L) -> input scaling -> per-bin scores (B, L), all in torch so
gradients reach the raw frame. Each function mirrors a numpy reference used in
Steps 1-2 (checked in tests/test_step4_torch.py):

- `minmax`        <- data._minmax / make_frames scaling (CFAR and paper/widths models)
- `robust`        <- data.robust_scale (noise recipe); numpy's median of an even
                     count averages the two middle values, so we do the same
- `cfar`          <- cfar.cfar_scores, including the edge handling (missing cells)
- `RFLegoScorer`  <- gate.rflego_scores, with the model in eval mode (dropout off)

min, max, median and the OS order statistic are piecewise linear, so their
gradients are subgradients (torch routes them to the selected element).
"""

from __future__ import annotations

import numpy as np
import torch

from rflvuls.cfar import EPS, VARIANTS, _side_windows


def minmax(raw: torch.Tensor) -> torch.Tensor:
    lo = raw.amin(dim=-1, keepdim=True)
    span = raw.amax(dim=-1, keepdim=True) - lo
    return torch.where(span > 0, (raw - lo) / torch.where(span > 0, span, torch.ones_like(span)),
                       torch.zeros_like(raw))


def _median(x: torch.Tensor) -> torch.Tensor:
    """numpy-compatible median over the last axis (mean of the two middle values)."""
    n = x.shape[-1]
    s = torch.sort(x, dim=-1).values
    if n % 2:
        return s[..., n // 2 : n // 2 + 1]
    return 0.5 * (s[..., n // 2 - 1 : n // 2] + s[..., n // 2 : n // 2 + 1])


def robust(raw: torch.Tensor) -> torch.Tensor:
    med = _median(raw)
    sigma = 1.4826 * _median((raw - med).abs())
    return (raw - med) / torch.where(sigma > 0, sigma, torch.ones_like(sigma))


SCALERS = {"minmax": minmax, "robust": robust}


class CFAR:
    """Torch CFAR statistic for one (variant, guard, train) setting and frame length."""

    def __init__(self, variant: str, guard: int, train: int, n_bins: int, device,
                 os_rank: float = 0.75) -> None:
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        left, right = _side_windows(n_bins, guard, train)
        both = np.concatenate([left, right], axis=-1)

        def t(a):
            return torch.as_tensor(a, device=device)

        self.idx = {k: t(np.where(a < 0, 0, a)) for k, a in (("l", left), ("r", right), ("b", both))}
        self.ok = {k: t(a >= 0) for k, a in (("l", left), ("r", right), ("b", both))}
        if variant == "os":
            count = (both >= 0).sum(axis=-1)
            self.k = t(np.floor(os_rank * (count - 1)).astype(np.int64))

    def _side(self, x: torch.Tensor, key: str) -> tuple[torch.Tensor, torch.Tensor]:
        vals = x[:, self.idx[key]]  # (B, L, T)
        ok = self.ok[key]
        return vals, ok

    def _mean(self, x: torch.Tensor, key: str) -> torch.Tensor:
        vals, ok = self._side(x, key)
        cnt = ok.sum(-1)
        s = torch.where(ok, vals, torch.zeros_like(vals)).sum(-1)
        return s / torch.clamp(cnt, min=1), cnt > 0

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.variant == "os":
            vals, ok = self._side(x, "b")
            vals = torch.where(ok, vals, torch.full_like(vals, float("inf")))
            ordered = torch.sort(vals, dim=-1).values
            k = self.k[None, :, None].expand(x.shape[0], -1, 1)
            noise = torch.gather(ordered, -1, k)[..., 0]
        elif self.variant == "ca":
            noise, _ = self._mean(x, "b")
        else:
            ml, okl = self._mean(x, "l")
            mr, okr = self._mean(x, "r")
            pick = torch.maximum if self.variant == "go" else torch.minimum
            noise = torch.where(okl & okr, pick(ml, mr), torch.where(okl, ml, mr))
        return x / (noise + EPS)


_FROZEN: dict[int, torch.Tensor] = {}  # id -> tensor of cached, parameter-free SSM matrices


def freeze_ssm_kernels(model: torch.nn.Module) -> torch.nn.Module:
    """Cache each state-space layer's discretized (A, B) and Krylov kernel.

    Upstream recomputes them on every forward (256 batched 256x256 solves and
    matrix powers), which costs far more than the batch itself. With frozen
    weights they are constants, so we compute them once with upstream's own
    functions and return the cached tensors; no upstream code is copied or
    changed, and outputs are bit-identical (tests/test_step4_margin.py).
    """
    import rflego.modules.detector as up

    for p in model.parameters():
        p.requires_grad_(False)
    for layer in getattr(model, "layers", []):
        tr = layer.transition
        if "gbt_A" in tr.__dict__:
            continue
        with torch.no_grad():
            A, B = tr.gbt_A(layer.dt), tr.gbt_B(layer.dt)
        _FROZEN[id(A)], _FROZEN[id(B)] = A, B
        tr.gbt_A = lambda dt, _A=A, **kw: _A  # instance attributes shadow the methods
        tr.gbt_B = lambda dt, _B=B, **kw: _B
    if not getattr(up.compute_krylov, "_rflv_memo", False):
        orig, cache = up.compute_krylov, {}

        def compute_krylov(L, A, b):
            if _FROZEN.get(id(A)) is A and _FROZEN.get(id(b)) is b:
                key = (L, id(A), id(b))
                if key not in cache:
                    with torch.no_grad():
                        cache[key] = orig(L, A, b)
                return cache[key]
            return orig(L, A, b)

        compute_krylov._rflv_memo = True
        up.compute_krylov = compute_krylov
    return model


class RFLegoScorer:
    """Wraps a trained DetectorModel: (B, L) model input -> (B, L) logits, differentiable."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = freeze_ssm_kernels(model.eval())

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x.permute(1, 0)).permute(1, 0)


class Pipeline:
    """Raw frame -> scores for one detector, with its frozen threshold."""

    def __init__(self, name: str, scaler: str, scorer, threshold: float) -> None:
        self.name, self.scaler, self.scorer, self.threshold = name, scaler, scorer, float(threshold)

    def __call__(self, raw: torch.Tensor) -> torch.Tensor:
        return self.scorer(SCALERS[self.scaler](raw))
