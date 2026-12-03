"""One detection extractor and matching rule shared by every detector.

Rule, applied identically to RF-LEGO and CFAR:
1. A bin is "on" when its score exceeds the threshold.
2. Each run of adjacent "on" bins is one detection, located at its highest score.
3. A target is detected if any detection lies within +-tol bins of its centre.
4. A detection is a false alarm if no target centre lies within +-tol bins of it.
False-alarm rate = false alarms / total bins; detection rate = detected targets / targets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rflvuls.data import Frames


def extract(scores: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (frame index, bin) of each detection for scores of shape (n, L)."""
    n, L = scores.shape
    on = np.zeros((n, L + 1), dtype=bool)  # extra off column separates frames
    on[:, :L] = scores > threshold
    flat_on = on.ravel()
    if not flat_on.any():
        return np.empty(0, np.int64), np.empty(0, np.int64)
    edges = np.diff(np.concatenate([[0], flat_on.view(np.int8), [0]]))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)

    lengths = ends - starts
    run_id = np.repeat(np.arange(starts.size), lengths)
    # Flat index of every "on" bin, grouped by run.
    pos = np.arange(lengths.sum()) + np.repeat(starts - (np.cumsum(lengths) - lengths), lengths)
    flat_scores = np.full((n, L + 1), -np.inf)
    flat_scores[:, :L] = scores
    vals = flat_scores.ravel()[pos]
    order = np.lexsort((-vals, run_id))  # within each run, highest score first
    first = np.flatnonzero(np.r_[True, np.diff(run_id[order]) != 0])
    peak = pos[order][first]
    return peak // (L + 1), peak % (L + 1)


def _near(frame: np.ndarray, pos: np.ndarray, n: int, L: int, tol: int) -> np.ndarray:
    """Boolean (n, L) mask of bins within +-tol of the given points."""
    mask = np.zeros((n, L), dtype=bool)
    for off in range(-tol, tol + 1):
        p = pos + off
        ok = (p >= 0) & (p < L)
        mask[frame[ok], p[ok]] = True
    return mask


@dataclass
class Rates:
    detection_rate: float
    false_alarm_rate: float
    hits: np.ndarray  # (T,) bool, per target
    n_false_alarms: int
    n_bins: int


def evaluate(scores: np.ndarray, frames: Frames, threshold: float, tol: int) -> Rates:
    n, L = scores.shape
    df, dp = extract(scores, threshold)
    near_target = _near(frames.target_frame, frames.target_pos, n, L, tol)
    false_alarms = int(np.sum(~near_target[df, dp]))
    near_det = _near(df, dp, n, L, tol)
    hits = near_det[frames.target_frame, frames.target_pos]
    return Rates(
        detection_rate=float(hits.mean()) if hits.size else float("nan"),
        false_alarm_rate=false_alarms / (n * L),
        hits=hits,
        n_false_alarms=false_alarms,
        n_bins=n * L,
    )


def calibrate(scores: np.ndarray, frames: Frames, target_far: float, tol: int) -> float:
    """Lowest threshold whose false-alarm rate on `frames` is <= target_far.

    Searches candidate thresholds taken from the score distribution by bisection,
    assuming the false-alarm rate falls as the threshold rises.
    """
    finite = scores[np.isfinite(scores)]
    cands = np.unique(np.quantile(finite, np.linspace(0.5, 1.0, 4001)))
    lo, hi = 0, cands.size - 1
    if evaluate(scores, frames, cands[hi], tol).false_alarm_rate > target_far:
        return float(cands[hi])
    while lo < hi:
        mid = (lo + hi) // 2
        if evaluate(scores, frames, cands[mid], tol).false_alarm_rate <= target_far:
            hi = mid
        else:
            lo = mid + 1
    return float(cands[lo])


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k / n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return float(centre - half), float(centre + half)
