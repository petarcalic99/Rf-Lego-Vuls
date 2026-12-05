import numpy as np
import pytest

from rflvuls.fmcw import (
    FAR_DIST_RANGE, FREQ_RANGE, NEAR_DIST_RANGE, TARGET_POS_RANGE, fmcw_spike_layout, make_fmcw_frames,
    make_fmcw_spike_frames,
)

N, SEED = 2000, 6101


def test_noise_and_target_power():
    empty = make_fmcw_frames(N, 1, num_targets_range=(0, 1))
    assert empty.target_pos.size == 0 and np.all(empty.raw >= 0)
    assert abs((empty.raw**2).mean() - 1.0) < 0.02  # unit noise power per bin
    sf = make_fmcw_spike_frames(N, SEED, 25.0, None)
    peak = sf.frames.raw[np.arange(N), sf.frames.target_pos] ** 2
    # On-grid peak is 25 dB; off-grid scalloping loses at most 1.42 dB for a Hann window.
    assert 23.3 < 10 * np.log10(np.median(peak)) < 25.2
    # The peak lies on the labelled bin or, for ranges near a bin edge, its neighbour.
    assert np.mean(np.abs(np.argmax(sf.frames.raw, axis=1) - sf.frames.target_pos) <= 1) > 0.995


def test_training_frames_labels_and_scaling():
    fr = make_fmcw_frames(500, 2)
    assert fr.target_pos.min() >= FREQ_RANGE[0] and fr.target_pos.max() <= FREQ_RANGE[1]
    assert fr.target_pos.size >= int(fr.labels.sum())  # two targets can share a bin
    np.testing.assert_allclose(fr.x.max(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(fr.x.min(axis=1), 0.0, atol=1e-6)


def test_spike_geometry():
    lay = fmcw_spike_layout(N, SEED)
    t = lay["target"]
    assert t.min() >= TARGET_POS_RANGE[0] and t.max() < TARGET_POS_RANGE[1]
    assert set(np.unique(lay["side"])) == {-1, 1}
    for pl, (lo, hi) in (("far", FAR_DIST_RANGE), ("near", NEAR_DIST_RANGE)):
        sf = make_fmcw_spike_frames(N, SEED, 15.0, 30.0, pl)
        d = np.abs(sf.spike_pos - sf.frames.target_pos)
        assert np.array_equal(d, sf.dist) and d.min() >= lo and d.max() < hi
        assert np.array_equal(np.sign(sf.spike_pos - t), lay["side"])
        assert sf.spike_pos.min() >= FREQ_RANGE[0] and sf.spike_pos.max() <= FREQ_RANGE[1]
        peak = sf.frames.raw[np.arange(N), sf.spike_pos] ** 2
        assert 43.3 < 10 * np.log10(np.median(peak)) < 45.3  # 15 + 30 dB


def test_cells_are_paired():
    a = make_fmcw_spike_frames(200, SEED, 10.0, None)
    b = make_fmcw_spike_frames(200, SEED, 25.0, 50.0, "near")
    np.testing.assert_array_equal(a.frames.target_pos, b.frames.target_pos)
    np.testing.assert_array_equal(a.side, b.side)
    # Far from both tones the profiles are noise only, so they agree in every cell.
    c = make_fmcw_spike_frames(200, SEED, 25.0, None)
    far_bins = np.abs(np.arange(128)[None, :] - a.frames.target_pos[:, None]) > 30
    assert np.allclose(a.frames.raw[far_bins], c.frames.raw[far_bins], rtol=0.05, atol=0.05)


def test_bad_placement():
    with pytest.raises(ValueError):
        make_fmcw_spike_frames(5, SEED, 10.0, 10.0, "mid")
