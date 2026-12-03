"""Classical CFAR detectors on 1-D frames.

Each detector returns a per-bin score: the cell under test divided by a noise
estimate from `train` cells on each side, skipping `guard` cells next to it. A
bin is declared when its score exceeds a threshold (calibrated in scoring.py).
Windows are truncated at the frame edges; a bin with no training cells on one
side uses the other side only.
"""

from __future__ import annotations

import warnings

import numpy as np

VARIANTS = ("ca", "go", "so", "os")
EPS = 1e-9


def _side_windows(n_bins: int, guard: int, train: int) -> tuple[np.ndarray, np.ndarray]:
    """Index arrays (L, train) for left and right training cells; -1 marks missing cells."""
    i = np.arange(n_bins)[:, None]
    k = np.arange(1, train + 1)[None, :]
    left = i - guard - k
    right = i + guard + k
    left[(left < 0)] = -1
    right[(right >= n_bins)] = -1
    return left, right


def _gather(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """x: (n, L); idx: (L, T) with -1 as missing -> (n, L, T) with NaN for missing."""
    out = x[:, np.where(idx < 0, 0, idx)]
    out[:, idx < 0] = np.nan
    return out


def cfar_scores(
    x: np.ndarray,
    variant: str,
    guard: int,
    train: int,
    os_rank: float = 0.75,
) -> np.ndarray:
    """Return CFAR test statistics, shape (n, L), for frames `x` of shape (n, L)."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown CFAR variant {variant!r}; expected one of {VARIANTS}")
    x = np.asarray(x, dtype=np.float64)
    left_idx, right_idx = _side_windows(x.shape[1], guard, train)
    left = _gather(x, left_idx)
    right = _gather(x, right_idx)

    # Edge bins can have an empty side; nanmean then warns and returns NaN, handled below.
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if variant == "os":
            # Order statistic over the available cells: sort with missing cells
            # (+inf) last, then take the floor(os_rank * (count - 1))-th value.
            both = np.concatenate([left, right], axis=-1)
            count = np.sum(~np.isnan(both), axis=-1)
            ordered = np.sort(np.where(np.isnan(both), np.inf, both), axis=-1)
            k = np.floor(os_rank * (count - 1)).astype(np.int64)
            noise = np.take_along_axis(ordered, k[..., None], axis=-1)[..., 0]
        else:
            m_left = np.nanmean(left, axis=-1)
            m_right = np.nanmean(right, axis=-1)
            if variant == "ca":
                noise = np.nanmean(np.concatenate([left, right], axis=-1), axis=-1)
            elif variant == "go":
                noise = np.fmax(m_left, m_right)  # fmax ignores a missing side
            else:  # "so"
                noise = np.fmin(m_left, m_right)
    return x / (noise + EPS)
