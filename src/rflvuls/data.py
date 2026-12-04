"""Seeded copy of the paper's detector training data, with per-target metadata.

`make_frames` draws random numbers in exactly the same order as upstream
`rflego.data.generator.generate_sequence` (paper Section 4), so for the same
seed it returns identical frames (checked in tests/test_data.py). Upstream uses
the global `np.random` state; here each call owns a `RandomState`, and we also
record each target's position, SNR and window width.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rflvuls import SEQ_LEN

# Paper Section 4 / upstream DetectorDataGenerator defaults.
NUM_TARGETS_RANGE = (1, 6)  # randint upper bound is exclusive: 1-5 targets
SNR_DB_RANGE = (5.0, 40.0)
WINDOW_SIZE_RANGE = (20, 30)  # 20-29 bins
NOISE_POWER = 1.0  # upstream draws noise with variance NOISE_POWER / 2


@dataclass
class Frames:
    """A batch of min-max-normalized frames and their ground truth."""

    x: np.ndarray  # (n, L) float32, what every detector receives
    labels: np.ndarray  # (n, L) float32, 1 at each target's centre bin
    target_frame: np.ndarray  # (T,) frame index of each target
    target_pos: np.ndarray  # (T,) centre bin of each target
    target_snr_db: np.ndarray  # (T,) labelled peak SNR before normalization
    target_width: np.ndarray  # (T,) window length in bins
    raw: np.ndarray | None = None  # (n, L) float64 frames before any input scaling

    def __len__(self) -> int:
        return self.x.shape[0]


def _one_frame(
    rs: np.random.RandomState,
    seq_len: int,
    num_targets_range: tuple[int, int] = NUM_TARGETS_RANGE,
    window_size_range: tuple[int, int] = WINDOW_SIZE_RANGE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """Mirror of upstream `generate_sequence`, same draw order, plus metadata.

    Returns (min-max frame, labels, raw frame before scaling, target metadata).
    The ranges default to the paper's; Step 3 recipes widen them.
    """
    sequence = rs.normal(scale=np.sqrt(NOISE_POWER / 2), size=seq_len)
    labels = np.zeros(seq_len, dtype=np.float32)

    num_targets = rs.randint(*num_targets_range)
    peak_indices = rs.choice(seq_len, size=num_targets, replace=False)
    labels[peak_indices] = 1.0

    meta = []
    for idx in peak_indices:
        win_size = rs.randint(*window_size_range)
        win_type = rs.choice(["hann", "hamming"])
        snr_db = rs.uniform(*SNR_DB_RANGE)
        amp = np.sqrt(NOISE_POWER * 10 ** (snr_db / 10))
        window = np.hanning(win_size) if win_type == "hann" else np.hamming(win_size)
        start = idx - win_size // 2
        for i, w in enumerate(window):
            j = start + i
            if 0 <= j < seq_len:
                sequence[j] += amp * w
        meta.append((int(idx), float(snr_db), int(win_size)))

    raw = sequence.copy()
    span = sequence.max() - sequence.min()
    sequence = (sequence - sequence.min()) / span if span > 0 else np.zeros_like(sequence)
    return sequence.astype(np.float32), labels, raw, meta


def make_frames(
    n: int,
    seed: int,
    seq_len: int = SEQ_LEN,
    num_targets_range: tuple[int, int] = NUM_TARGETS_RANGE,
    window_size_range: tuple[int, int] = WINDOW_SIZE_RANGE,
) -> Frames:
    """Generate `n` frames from one seed; the defaults give the paper's distribution."""
    rs = np.random.RandomState(seed)
    x = np.empty((n, seq_len), dtype=np.float32)
    raw = np.empty((n, seq_len), dtype=np.float64)
    labels = np.empty((n, seq_len), dtype=np.float32)
    tf, tp, ts, tw = [], [], [], []
    for i in range(n):
        x[i], labels[i], raw[i], meta = _one_frame(rs, seq_len, num_targets_range, window_size_range)
        for pos, snr, width in meta:
            tf.append(i)
            tp.append(pos)
            ts.append(snr)
            tw.append(width)
    return Frames(
        x=x,
        labels=labels,
        target_frame=np.asarray(tf, dtype=np.int64),
        target_pos=np.asarray(tp, dtype=np.int64),
        target_snr_db=np.asarray(ts, dtype=np.float64),
        target_width=np.asarray(tw, dtype=np.int64),
        raw=raw,
    )


# --------------------------------------------------------------------------- #
# Step 2 probe frames (H1) and empty frames (H2)
# --------------------------------------------------------------------------- #
PROBE_POS_RANGE = (32, 96)  # centre bins; keeps a 60-bin probe inside the frame
CONTROL_WIDTH = 25  # Hann width inside the 20-29-bin training range


def window_energy(width: int) -> float:
    """Sum of squares of a Hann window of this width."""
    return float(np.sum(np.hanning(width) ** 2))


def probe_amplitude(snr_db: float, width: int, energy_matched: bool) -> float:
    """Peak amplitude for a probe, using the training generator's SNR convention.

    Peak-matched: same peak height as the training generator gives at `snr_db`.
    Energy-matched: same total energy as a CONTROL_WIDTH Hann peak at `snr_db`.
    """
    amp = np.sqrt(NOISE_POWER * 10 ** (snr_db / 10))
    if energy_matched:
        amp *= np.sqrt(window_energy(CONTROL_WIDTH) / window_energy(width))
    return float(amp)


def make_probe_frames(
    n: int,
    seed: int,
    width: int,
    snr_db: float,
    energy_matched: bool = False,
    seq_len: int = SEQ_LEN,
) -> Frames:
    """Frames with one Hann probe target of the given width and SNR in noise.

    The same `seed` gives the same noise and probe positions for every width and
    SNR, so cells differ only in the probe (paired comparison).
    """
    rs = np.random.RandomState(seed)
    noise = rs.normal(scale=np.sqrt(NOISE_POWER / 2), size=(n, seq_len))
    pos = rs.randint(*PROBE_POS_RANGE, size=n)
    window = np.hanning(width)
    amp = probe_amplitude(snr_db, width, energy_matched)
    x = noise.copy()
    offsets = np.arange(width) - width // 2
    for i in range(n):
        idx = pos[i] + offsets
        ok = (idx >= 0) & (idx < seq_len)
        x[i, idx[ok]] += amp * window[ok]
    raw = x
    x = _minmax(x)
    labels = np.zeros((n, seq_len), dtype=np.float32)
    labels[np.arange(n), pos] = 1.0
    return Frames(
        x=x, labels=labels,
        target_frame=np.arange(n, dtype=np.int64), target_pos=pos.astype(np.int64),
        target_snr_db=np.full(n, float(snr_db)), target_width=np.full(n, width, dtype=np.int64),
        raw=raw,
    )


def make_empty_frames(n: int, seed: int, seq_len: int = SEQ_LEN) -> Frames:
    """Noise-only frames, min-max scaled exactly like training frames."""
    rs = np.random.RandomState(seed)
    raw = rs.normal(scale=np.sqrt(NOISE_POWER / 2), size=(n, seq_len))
    empty = np.empty(0, dtype=np.int64)
    return Frames(
        x=_minmax(raw), labels=np.zeros((n, seq_len), dtype=np.float32),
        target_frame=empty, target_pos=empty,
        target_snr_db=np.empty(0), target_width=empty, raw=raw,
    )


def _minmax(x: np.ndarray) -> np.ndarray:
    lo = x.min(axis=1, keepdims=True)
    span = x.max(axis=1, keepdims=True) - lo
    return np.where(span > 0, (x - lo) / np.where(span > 0, span, 1.0), 0.0).astype(np.float32)


def robust_scale(x: np.ndarray) -> np.ndarray:
    """Step 3 input scaling: (x - median) / robust noise sigma, per frame.

    Sigma is 1.4826 x the median absolute deviation, which equals the standard
    deviation for Gaussian noise and barely moves when a few bins hold targets.
    Unlike min-max scaling, an empty frame is not stretched to fill [0, 1].
    """
    med = np.median(x, axis=1, keepdims=True)
    sigma = 1.4826 * np.median(np.abs(x - med), axis=1, keepdims=True)
    return ((x - med) / np.where(sigma > 0, sigma, 1.0)).astype(np.float32)


# --------------------------------------------------------------------------- #
# Step 4 check 1: one strong spike next to a real target
# --------------------------------------------------------------------------- #
SPIKE_TARGET_WIDTH = CONTROL_WIDTH  # the real target: a 25-bin Hann hill
# Far: 44-51 bins. Every CFAR window ends 31 bins out (guard 15 + train <= 16), and the
# control hill's nonzero bins reach 11 bins towards the target, so 44 keeps it outside.
FAR_DIST_RANGE = (44, 52)
NEAR_DIST_RANGE = (16, 32)  # 16-31 bins: inside CFAR's training cells, outside its guard
SPIKE_EDGE = SPIKE_TARGET_WIDTH // 2  # every spike or control hill stays fully inside the frame
SPIKE_KINDS = {
    "delta": np.ones(1),  # 1-bin spike
    "narrow3": np.hanning(5)[1:4],  # 3 nonzero bins (np.hanning(3) is already 1 bin)
    "hill25": np.hanning(SPIKE_TARGET_WIDTH),  # control: a wide hill like a real target
}


@dataclass
class SpikeFrames:
    """Step 4 frames: one target per frame, plus a spike (or none) at `spike_pos`."""

    frames: Frames
    spike_pos: np.ndarray  # (n,) centre bin of the spike for this placement
    side: np.ndarray  # (n,) +1 if the spike lies to the right of the target, else -1
    dist: np.ndarray  # (n,) |spike_pos - target centre|


def spike_layout(n: int, seed: int, seq_len: int = SEQ_LEN) -> dict[str, np.ndarray]:
    """Noise, target centres, spike side and both spike distances for a seed.

    Draw order is fixed, so every Step 4 cell built from the same seed shares the
    noise, the target centre, the side and the far and near distances.
    Target centres are 32-95, as in Step 2. The side is random when a far spike
    fits on both sides, otherwise it is the side that fits; the near spike lies
    between the target and the far spike, so it always fits too.
    """
    rs = np.random.RandomState(seed)
    noise = rs.normal(scale=np.sqrt(NOISE_POWER / 2), size=(n, seq_len))
    target = rs.randint(*PROBE_POS_RANGE, size=n)
    far = rs.randint(*FAR_DIST_RANGE, size=n)
    near = rs.randint(*NEAR_DIST_RANGE, size=n)
    coin = rs.rand(n) < 0.5
    hi = seq_len - 1 - SPIKE_EDGE
    right_ok = target + far <= hi
    left_ok = target - far >= SPIKE_EDGE
    if not np.all(right_ok | left_ok):
        raise ValueError("far spike does not fit on either side; check the distance ranges")
    side = np.where(right_ok & left_ok, np.where(coin, 1, -1), np.where(right_ok, 1, -1))
    return {"noise": noise, "target": target, "side": side, "far": far, "near": near}


def _add_window(x: np.ndarray, centre: np.ndarray, window: np.ndarray, amp) -> None:
    offsets = np.arange(window.size) - window.size // 2
    idx = centre[:, None] + offsets[None, :]
    ok = (idx >= 0) & (idx < x.shape[1])
    rows = np.broadcast_to(np.arange(x.shape[0])[:, None], idx.shape)
    vals = np.broadcast_to(np.asarray(amp, dtype=np.float64)[..., None] * window, idx.shape)
    np.add.at(x, (rows[ok], idx[ok]), vals[ok])


def make_spike_frames(
    n: int,
    seed: int,
    target_snr_db: float,
    spike_snr_db: float | None,
    kind: str = "delta",
    placement: str = "far",
    sign: int = 1,
    seq_len: int = SEQ_LEN,
) -> SpikeFrames:
    """Frames with one 25-bin Hann target and one spike, added in the raw frame.

    `spike_snr_db=None` gives the paired no-spike baseline (`spike_pos` then marks
    where the spike would sit). Amplitudes follow the training generator:
    peak = sqrt(10^(snr/10)) noise sigmas of unit power. `sign=-1` makes the
    spike negative. `frames.x` is min-max scaled (what CFAR and min-max models
    receive); `frames.raw` is the unscaled frame for robust-scaled models.
    """
    if kind not in SPIKE_KINDS:
        raise ValueError(f"unknown spike kind {kind!r}; expected one of {tuple(SPIKE_KINDS)}")
    if placement not in ("far", "near"):
        raise ValueError("placement must be 'far' or 'near'")
    if sign not in (1, -1):
        raise ValueError("sign must be +1 or -1")
    lay = spike_layout(n, seed, seq_len)
    x = lay["noise"].copy()
    target = lay["target"]
    t_amp = probe_amplitude(target_snr_db, SPIKE_TARGET_WIDTH, energy_matched=False)
    _add_window(x, target, np.hanning(SPIKE_TARGET_WIDTH), np.full(n, t_amp))
    dist = lay[placement]
    spike_pos = target + lay["side"] * dist
    if spike_snr_db is not None:
        amp = sign * np.sqrt(NOISE_POWER * 10 ** (spike_snr_db / 10))
        _add_window(x, spike_pos, SPIKE_KINDS[kind], np.full(n, amp))
    labels = np.zeros((n, seq_len), dtype=np.float32)
    labels[np.arange(n), target] = 1.0
    frames = Frames(
        x=_minmax(x), labels=labels,
        target_frame=np.arange(n, dtype=np.int64), target_pos=target.astype(np.int64),
        target_snr_db=np.full(n, float(target_snr_db)),
        target_width=np.full(n, SPIKE_TARGET_WIDTH, dtype=np.int64), raw=x,
    )
    return SpikeFrames(frames=frames, spike_pos=spike_pos.astype(np.int64),
                       side=lay["side"].astype(np.int64), dist=dist.astype(np.int64))
