import numpy as np
import pytest

from rflvuls.data import (
    FAR_DIST_RANGE, NEAR_DIST_RANGE, PROBE_POS_RANGE, SPIKE_EDGE, make_probe_frames,
    make_spike_frames, spike_layout,
)
from rflvuls.scoring import evaluate

N, SEED = 400, 6001


def _amp(snr_db):
    return np.sqrt(10 ** (snr_db / 10))


def test_positions_and_distances():
    lay = spike_layout(N, SEED)
    t, side = lay["target"], lay["side"]
    assert np.all((t >= PROBE_POS_RANGE[0]) & (t < PROBE_POS_RANGE[1]))
    for placement, (lo, hi) in (("far", FAR_DIST_RANGE), ("near", NEAR_DIST_RANGE)):
        sf = make_spike_frames(N, SEED, 20.0, 30.0, "hill25", placement)
        d = np.abs(sf.spike_pos - sf.frames.target_pos)
        assert np.array_equal(d, sf.dist) and d.min() >= lo and d.max() < hi
        assert np.array_equal(np.sign(sf.spike_pos - t), side)
        # A 25-bin hill at the spike site stays fully inside the frame.
        assert sf.spike_pos.min() >= SPIKE_EDGE and sf.spike_pos.max() <= 127 - SPIKE_EDGE
    # Far: outside every CFAR window (guard 15 + train 16) even for the hill's nonzero tail (11 bins).
    assert FAR_DIST_RANGE[0] - 11 > 31
    # Near: inside the training cells, outside the guard.
    assert NEAR_DIST_RANGE[0] > 15 and NEAR_DIST_RANGE[1] - 1 <= 31
    # Both sides occur.
    assert set(np.unique(side)) == {-1, 1}


def test_amplitudes_and_shapes():
    base = make_spike_frames(N, SEED, 15.0, None)
    for kind, nz in (("delta", [1.0]), ("narrow3", [0.5, 1.0, 0.5]), ("hill25", list(np.hanning(25)))):
        for sign in (1, -1):
            sf = make_spike_frames(N, SEED, 15.0, 40.0, kind, "far", sign)
            diff = sf.frames.raw - base.frames.raw
            offs = np.arange(len(nz)) - len(nz) // 2
            for i in range(0, N, 37):
                expect = np.zeros(128)
                expect[sf.spike_pos[i] + offs] = sign * _amp(40.0) * np.asarray(nz)
                np.testing.assert_allclose(diff[i], expect, atol=1e-9)
    # Target: 25-bin Hann at peak sqrt(10^(snr/10)), as in Step 2's probes.
    noise_only = base.frames.raw - make_spike_frames(N, SEED, 0.0, None).frames.raw
    i = 5
    peak = noise_only[i, base.frames.target_pos[i]]
    assert np.isclose(peak, _amp(15.0) - _amp(0.0))
    # Min-max frame is derived from the raw frame.
    x = base.frames.raw
    np.testing.assert_allclose(base.frames.x, (x - x.min(1, keepdims=True)) / np.ptp(x, 1, keepdims=True),
                               atol=1e-6)


def test_cells_are_paired():
    a = make_spike_frames(N, SEED, 10.0, 0.0, "delta", "far", 1)
    b = make_spike_frames(N, SEED, 25.0, 60.0, "narrow3", "near", -1)
    la = spike_layout(N, SEED)
    np.testing.assert_array_equal(a.frames.target_pos, b.frames.target_pos)
    np.testing.assert_array_equal(a.side, b.side)
    # Same noise: subtracting the known target and spike leaves identical noise.
    for sf, (tsnr, ssnr, nz, sign) in ((a, (10.0, 0.0, [1.0], 1)), (b, (25.0, 60.0, [0.5, 1, 0.5], -1))):
        r = sf.frames.raw.copy()
        offs = np.arange(25) - 12
        for i in range(N):
            r[i, sf.frames.target_pos[i] + offs] -= _amp(tsnr) * np.hanning(25)
            o = np.arange(len(nz)) - len(nz) // 2
            r[i, sf.spike_pos[i] + o] -= sign * _amp(ssnr) * np.asarray(nz)
        np.testing.assert_allclose(r, la["noise"], atol=1e-9)
    # Near spike lies between the target and the far spike.
    far = make_spike_frames(N, SEED, 10.0, 0.0, placement="far")
    assert np.all(np.abs(b.spike_pos - b.frames.target_pos) < np.abs(far.spike_pos - far.frames.target_pos))


def test_baseline_target_matches_step2_probe_shape():
    # Same target shape and amplitude as a Step 2 width-25 peak-matched probe.
    sf = make_spike_frames(50, SEED, 20.0, None)
    pr = make_probe_frames(50, SEED, 25, 20.0)
    i = 0
    seg_s = sf.frames.raw[i] - spike_layout(50, SEED)["noise"][i]
    rs = np.random.RandomState(SEED)
    noise_p = rs.normal(scale=np.sqrt(0.5), size=(50, 128))
    seg_p = pr.raw[i] - noise_p[i]
    np.testing.assert_allclose(np.sort(seg_s)[-25:], np.sort(seg_p)[-25:], atol=1e-9)


def test_cell_stats_agrees_with_evaluate():
    from rflvuls.step4_spike import cell_stats, paired_drop

    sf = make_spike_frames(N, SEED, 15.0, 20.0, "delta", "near", 1)
    rng = np.random.default_rng(0)
    s = rng.uniform(size=(N, 128))
    for tol in (3, 12):
        hit, sdet, other = cell_stats(s, 0.97, tol, sf.frames.target_pos, sf.spike_pos)
        r = evaluate(s, sf.frames, 0.97, tol)
        np.testing.assert_array_equal(hit, r.hits)
        assert other <= r.n_false_alarms
    pd = paired_drop(np.array([1, 1, 1, 0], bool), np.array([0, 1, 1, 1], bool))
    assert pd["b"] == 1 and pd["c"] == 1 and pd["drop"] == 0.0


def test_bad_arguments():
    with pytest.raises(ValueError):
        make_spike_frames(5, SEED, 10.0, 10.0, kind="wide")
    with pytest.raises(ValueError):
        make_spike_frames(5, SEED, 10.0, 10.0, placement="mid")
