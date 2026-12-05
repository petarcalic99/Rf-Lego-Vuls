import numpy as np
import pytest

from rflvuls.data import make_empty_frames, make_probe_frames
from rflvuls.step4_empty import (
    BELOW_GRID, FOUND, MARGIN0, NEVER, SHAPES, amplitude, energy_offset_db, make_detect,
    make_scene, search, shape_location, unit_shape,
)


def test_scene_is_paired_with_step2_probe_frames():
    sc = make_scene(40, seed=7001)
    assert np.array_equal(sc.noise, make_empty_frames(40, seed=7001).raw)
    # noise + a * hann25 at pos reproduces Step 2's probe frame bit for bit.
    raw = sc.noise + amplitude(12.0) * unit_shape("hann25", sc)
    np.testing.assert_allclose(raw, make_probe_frames(40, 7001, 25, 12.0).raw, atol=1e-12)
    assert np.all((sc.pos >= 32) & (sc.pos <= 95))
    assert np.all((sc.cycles >= 1) & (sc.cycles <= 3))
    # Same seed -> same scene for every shape and call.
    again = make_scene(40, seed=7001)
    assert np.array_equal(again.pos, sc.pos) and np.array_equal(again.phase, sc.phase)


@pytest.mark.parametrize("shape", SHAPES)
def test_unit_shapes_have_peak_one_and_right_place(shape):
    sc = make_scene(200, seed=7002)
    u = unit_shape(shape, sc)
    assert u.shape == sc.noise.shape
    assert np.allclose(u.max(axis=1), 1.0, atol=0.02)
    loc = shape_location(shape, sc, u)
    if shape.startswith("hann"):
        w = int(shape[4:])
        assert np.all(u[np.arange(200), sc.pos] == u.max(axis=1))
        assert np.all((u > 0).sum(axis=1) == w - 2)  # Hann ends are zero
        assert np.array_equal(loc, sc.pos)
    elif shape == "step":
        assert np.all(u[np.arange(200), sc.pos] == 1) and np.all(u[np.arange(200), sc.pos - 1] == 0)
        assert np.all(u[:, -1] == 1) and np.all(u[:, 0] == 0)
        assert np.array_equal(loc, sc.pos)
    elif shape == "ramp":
        assert np.all(u[:, 0] == 0) and np.all(u[:, -1] == 1)
        assert np.all(np.diff(u, axis=1) > 0)
    elif shape == "ripple":
        assert np.allclose(u.min(axis=1), -1.0, atol=0.02)
        zero_cross = np.sum(np.diff(np.sign(u), axis=1) != 0, axis=1)
        assert np.all((zero_cross >= 1) & (zero_cross <= 7))
    elif shape == "hump":
        assert np.array_equal(np.argmax(u, axis=1), sc.pos)
        half = (u >= 0.5).sum(axis=1)
        assert np.all(np.abs(half - 59) <= 2)  # FWHM about 59 bins when not truncated


def test_heights_and_energy_follow_generator_convention():
    assert np.isclose(amplitude(20.0), 10.0)  # sqrt(NOISE_POWER * 10^(20/10))
    assert amplitude(-np.inf) == 0.0
    sc = make_scene(10, seed=7003)
    u = unit_shape("step", sc)
    # Energy re. noise 0.5 per bin: a^2 * n_bins / 0.5, so offset = 10 log10(2 * n_bins).
    np.testing.assert_allclose(energy_offset_db(u), 10 * np.log10(2 * (128 - sc.pos)))


def test_search_finds_known_crossing_on_synthetic_score():
    # Zero noise and score = raw frame: a Hann-25 hill crosses threshold 3.0 when its
    # peak amplitude reaches 3, i.e. at 20 log10(3) = 9.54 dB.
    sc = make_scene(30, seed=7004)
    sc.noise[:] = 0.0
    sc.noise[0, 5] = 5.0  # frame 0 already fires far from the hill
    sc.noise[1, sc.pos[1] + 1] = 5.0  # frame 1 already fires at the hill: margin 0 for both
    u = unit_shape("hann25", sc)
    det = make_detect(sc, u, sc.pos, lambda raw: raw,
                      [("local", 3.0, 3), ("any", 3.0, 3)])
    res = search(det, 30, np.arange(-10, 61, 2.0), refine=0.25)
    truth = 20 * np.log10(3.0)
    local, anyd = res.thr_db[:, 0], res.thr_db[:, 1]
    assert res.status[0, 1] == MARGIN0 and res.status[0, 0] == FOUND
    assert res.status[1, 0] == MARGIN0 and res.status[1, 1] == MARGIN0
    assert np.all(np.abs(local[[0] + list(range(2, 30))] - truth) <= 0.125 + 1e-9)
    assert np.all(np.abs(anyd[2:] - truth) <= 0.125 + 1e-9)
    assert np.all(res.offset[2:, 0] == 0) and not res.nonmono.any()


def test_search_flags_nonmonotone_below_grid_and_never():
    t = np.array([5.3, 30.1, -20.0, 100.0])

    def detect(fi, a):
        hit = (a >= t[fi]) & ~((fi == 1) & (a > 40))  # frame 1 switches off above 40 dB
        return hit[:, None], np.zeros((fi.size, 1), dtype=np.int64)

    res = search(detect, 4, np.arange(-10, 61, 2.0), refine=0.25)
    s, thr = res.status[:, 0], res.thr_db[:, 0]
    assert s.tolist() == [FOUND, FOUND, BELOW_GRID, NEVER]
    assert abs(thr[0] - 5.3) <= 0.125 and abs(thr[1] - 30.1) <= 0.125
    assert thr[2] == -10 and thr[3] == np.inf
    assert res.nonmono[:, 0].tolist() == [False, True, False, False]
