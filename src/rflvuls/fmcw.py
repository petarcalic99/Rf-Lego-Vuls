"""More realistic range profiles: FMCW beat signal -> Hann window -> FFT -> magnitude.

The paper's synthetic frames are signed Gaussian noise plus 20-29-bin Hann hills.
A real radar range profile differs in three ways that matter for Step 4:
- Every bin is a magnitude, so it is non-negative; noise is Rayleigh distributed.
- A point reflector is a complex tone in the beat signal. After a Hann window and
  an FFT it becomes a peak about 4 bins wide (mainlobe) with sidelobes falling
  from -31 dB. Off-grid ranges lose up to 1.4 dB (scalloping).
- Return powers follow the radar equation, so a strong reflector's sidelobes can
  cover nearby bins.

Bins are ordered by increasing range, as a range FFT gives them: a lower bin is
closer to the radar. SNR is the peak power of an on-grid target relative to the
mean noise power per bin (noise power per bin is 1 after normalization).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rflvuls import SEQ_LEN
from rflvuls.data import Frames, _minmax

N = SEQ_LEN
WINDOW = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N)  # periodic Hann
COHERENT_GAIN = float(WINDOW.sum())  # N / 2
NOISE_GAIN = float(np.sum(WINDOW**2))  # 3N / 8
# Targets stay away from the FFT wrap-around so mainlobes and near sidelobes stay in frame.
FREQ_RANGE = (4.0, 124.0)
SNR_DB_RANGE = (5.0, 40.0)  # same labelled-SNR range as the paper's generator


def amplitude(snr_db) -> np.ndarray:
    """Beat-signal amplitude whose on-grid peak power is `snr_db` above the noise per bin."""
    return np.sqrt(10 ** (np.asarray(snr_db, dtype=np.float64) / 10) * NOISE_GAIN) / COHERENT_GAIN


def complex_noise(rs: np.random.RandomState, shape) -> np.ndarray:
    """Circular complex Gaussian noise with unit power per sample."""
    return (rs.normal(size=shape) + 1j * rs.normal(size=shape)) / np.sqrt(2)


def add_tones(sig: np.ndarray, frame: np.ndarray, freq: np.ndarray, amp: np.ndarray,
              phase: np.ndarray) -> None:
    """Add one complex tone per (frame, freq in bins, amplitude, phase) to beat signals in place."""
    n = np.arange(N)
    tones = amp[:, None] * np.exp(1j * (2 * np.pi * freq[:, None] * n[None, :] / N + phase[:, None]))
    np.add.at(sig, frame, tones)


def range_profile(sig: np.ndarray) -> np.ndarray:
    """Magnitude range profile, normalized so noise power per bin is 1."""
    return np.abs(np.fft.fft(sig * WINDOW, axis=-1)) / np.sqrt(NOISE_GAIN)


def make_fmcw_frames(
    n: int,
    seed: int,
    num_targets_range: tuple[int, int] = (1, 6),
    snr_range: tuple[float, float] = SNR_DB_RANGE,
) -> Frames:
    """Training-style frames: 1-5 point targets (or 0-5) at uniform ranges and SNRs.

    `raw` holds the magnitude profile; `x` is its per-frame min-max scaling.
    Labels mark the nearest bin to each target's range.
    """
    rs = np.random.RandomState(seed)
    sig = complex_noise(rs, (n, N))
    k = rs.randint(*num_targets_range, size=n)
    frame = np.repeat(np.arange(n), k)
    t = frame.size
    freq = rs.uniform(*FREQ_RANGE, size=t)
    snr = rs.uniform(*snr_range, size=t)
    phase = rs.uniform(0, 2 * np.pi, size=t)
    add_tones(sig, frame, freq, amplitude(snr), phase)
    mag = range_profile(sig)
    pos = np.rint(freq).astype(np.int64)
    labels = np.zeros((n, N), dtype=np.float32)
    labels[frame, pos] = 1.0
    return Frames(x=_minmax(mag), labels=labels, target_frame=frame.astype(np.int64), target_pos=pos,
                  target_snr_db=snr, target_width=np.zeros(t, dtype=np.int64), raw=mag)


# --------------------------------------------------------------------------- #
# Step 4 check 1, realistic: one strong point reflector next to a target
# --------------------------------------------------------------------------- #
TARGET_POS_RANGE = (32, 96)  # integer centre bin; a sub-bin offset is added
# Far: 40-50 bins. CFAR windows here reach at most 8 + 16 = 24 bins, and a 75 dB
# reflector's Hann sidelobes fall below the noise about 15 bins out.
FAR_DIST_RANGE = (40, 51)
NEAR_DIST_RANGE = (8, 21)  # inside CFAR's training cells and the strong sidelobes


@dataclass
class FmcwSpikeFrames:
    frames: Frames
    spike_pos: np.ndarray  # (n,) nearest bin to the reflector
    side: np.ndarray  # (n,) +1: reflector beyond the target (farther range); -1: in front
    dist: np.ndarray  # (n,) |spike bin - target bin|


def fmcw_spike_layout(n: int, seed: int) -> dict[str, np.ndarray]:
    """Noise, target and reflector geometry and phases; fixed draw order for pairing."""
    rs = np.random.RandomState(seed)
    noise = complex_noise(rs, (n, N))
    target = rs.randint(*TARGET_POS_RANGE, size=n)
    t_frac = rs.uniform(-0.5, 0.5, size=n)
    far = rs.randint(*FAR_DIST_RANGE, size=n)
    near = rs.randint(*NEAR_DIST_RANGE, size=n)
    s_frac = rs.uniform(-0.5, 0.5, size=n)
    t_phase = rs.uniform(0, 2 * np.pi, size=n)
    s_phase = rs.uniform(0, 2 * np.pi, size=n)
    coin = rs.rand(n) < 0.5
    lo, hi = FREQ_RANGE
    right_ok = target + far + 0.5 <= hi
    left_ok = target - far - 0.5 >= lo
    if not np.all(right_ok | left_ok):
        raise ValueError("far reflector does not fit on either side; check the distance ranges")
    side = np.where(right_ok & left_ok, np.where(coin, 1, -1), np.where(right_ok, 1, -1))
    return {"noise": noise, "target": target, "t_frac": t_frac, "far": far, "near": near,
            "s_frac": s_frac, "t_phase": t_phase, "s_phase": s_phase, "side": side}


def make_fmcw_spike_frames(
    n: int,
    seed: int,
    target_snr_db: float,
    excess_db: float | None,
    placement: str = "far",
) -> FmcwSpikeFrames:
    """One point target plus one stronger point reflector `excess_db` above it.

    `excess_db=None` gives the paired no-reflector baseline. The target's range
    sits within half a bin of its labelled bin, and so does the reflector's.
    """
    if placement not in ("far", "near"):
        raise ValueError("placement must be 'far' or 'near'")
    lay = fmcw_spike_layout(n, seed)
    sig = lay["noise"].copy()
    rows = np.arange(n)
    target = lay["target"]
    add_tones(sig, rows, target + lay["t_frac"], np.full(n, amplitude(target_snr_db)), lay["t_phase"])
    dist = lay[placement]
    spike_pos = target + lay["side"] * dist
    if excess_db is not None:
        add_tones(sig, rows, spike_pos + lay["s_frac"], np.full(n, amplitude(target_snr_db + excess_db)),
                  lay["s_phase"])
    mag = range_profile(sig)
    labels = np.zeros((n, N), dtype=np.float32)
    labels[rows, target] = 1.0
    frames = Frames(x=_minmax(mag), labels=labels, target_frame=rows.astype(np.int64),
                    target_pos=target.astype(np.int64), target_snr_db=np.full(n, float(target_snr_db)),
                    target_width=np.zeros(n, dtype=np.int64), raw=mag)
    return FmcwSpikeFrames(frames=frames, spike_pos=spike_pos.astype(np.int64),
                           side=lay["side"].astype(np.int64), dist=dist.astype(np.int64))
