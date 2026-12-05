import numpy as np
import pytest

from rflvuls import step4_fixes as F


def _rs():
    return np.random.RandomState(0)


@pytest.mark.parametrize("effect,ci,spread,want", [
    (3.0, (2.0, 4.0), 1.0, "improves"),
    (-3.0, (-4.0, -2.0), 1.0, "worsens"),
    (3.0, (-0.5, 6.0), 1.0, "no clear difference"),   # CI includes 0
    (0.8, (0.5, 1.1), 1.0, "no clear difference"),    # CI excludes 0 but within seed spread
    (-0.8, (-1.1, -0.5), 1.0, "no clear difference"),
    (1.0, (0.5, 1.5), 1.0, "no clear difference"),    # equal to spread is not larger
])
def test_rule(effect, ci, spread, want):
    assert F.rule(effect, ci, spread) == want


def test_seed_spread_is_largest_pairwise_median():
    base = _rs().normal(size=500)
    paper = np.stack([base, base + 0.4, base - 0.7])
    assert F.seed_spread(paper) == pytest.approx(1.1)
    with pytest.raises(ValueError):
        F.seed_spread(paper[:1])


def _paper(n=800, offsets=(0.0, 0.5, -0.5, 0.2, -0.2), rs=None):
    rs = rs or _rs()
    base = rs.normal(scale=3.0, size=n)
    return base, np.stack([base + o + rs.normal(scale=0.3, size=n) for o in offsets])


@pytest.mark.parametrize("shift,want", [(3.0, "improves"), (-3.0, "worsens"), (0.0, "no clear difference")])
def test_compare_paired_shift(shift, want):
    rs = _rs()
    base, paper = _paper(rs=rs)
    fix = np.stack([base + shift + rs.normal(scale=0.3, size=base.size) for _ in range(2)])
    r = F.compare(fix, paper, rs, n_boot=400)
    assert r["verdict"] == want
    assert r["effect"] == pytest.approx(shift, abs=0.15)
    assert r["spread"] == pytest.approx(1.0, abs=0.1)
    assert len(r["per_fix_seed"]) == 2 and r["n_paper_seeds"] == 5


def test_compare_significant_but_within_spread():
    rs = _rs()
    base, paper = _paper(rs=rs)
    fix = np.stack([base + 0.6 + rs.normal(scale=0.3, size=base.size) for _ in range(2)])
    r = F.compare(fix, paper, rs, n_boot=400)
    assert r["ci95"][0] > 0          # clearly non-zero ...
    assert r["effect"] < r["spread"]  # ... but smaller than changing the paper seed
    assert r["verdict"] == "no clear difference"


def test_compare_joint_unit_axes_and_mean_stat():
    rs = _rs()
    # shares: fix fires (margin 0) on 20% of frames, paper on ~60% -> improves by ~40 points.
    paper = -(rs.uniform(size=(2, 3, 1000)) < np.array([0.58, 0.62])[:, None, None]).astype(float)
    fix = -(rs.uniform(size=(2, 3, 1000)) < 0.2).astype(float)
    r = F.compare(fix, paper, rs, n_boot=300, stat=np.mean)
    assert r["n_units"] == 3000
    assert r["effect"] == pytest.approx(0.4, abs=0.03)
    assert r["verdict"] == "improves"


def test_compare_replicates_widen_ci():
    rs = _rs()
    base, paper = _paper(n=30, rs=rs)
    fix = paper[:2] + 1.5
    tight = F.compare(fix, paper, np.random.RandomState(1), n_boot=300)
    reps = lambda a: a[None] + np.random.RandomState(2).normal(scale=5.0, size=(300,) + a.shape)  # noqa: E731
    wide = F.compare(fix, paper, np.random.RandomState(1), n_boot=300, fix_reps=reps(fix), paper_reps=reps(paper))
    assert wide["effect"] == tight["effect"]
    assert (wide["ci95"][1] - wide["ci95"][0]) > 2 * (tight["ci95"][1] - tight["ci95"][0])


def test_compare_rejects_uncensored():
    with pytest.raises(ValueError):
        F.compare(np.array([[1.0, np.inf]]), np.zeros((2, 2)), _rs())


def test_censor():
    x = F.censor([-np.inf, 1.0, np.inf], -12, 62)
    np.testing.assert_array_equal(x, [-12, 1.0, 62])


def test_spike_tolerance_matches_loop_and_censors():
    snrs = np.arange(0, 62, 2.0)
    rs = _rs()
    drops = rs.uniform(-0.05, 0.3, size=(50, snrs.size))
    se = np.full(snrs.size, 0.04)
    got = F.spike_tolerance(snrs, drops, se)
    for d, g in zip(drops, got):
        want = next((s for s, x in zip(snrs, d) if x >= F.DROP and x - 1.96 * 0.04 > 0), F.SPIKE_CENSOR_DB)
        assert g == want
    assert F.spike_tolerance(snrs, np.zeros(snrs.size), se) == F.SPIKE_CENSOR_DB
