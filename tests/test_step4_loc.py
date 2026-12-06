from types import SimpleNamespace

import numpy as np
import torch

from rflvuls import step4_loc as LOC
from rflvuls import step4_margin as M
from rflvuls.cfar import cfar_scores
from rflvuls.data import make_frames
from rflvuls.scoring import calibrate


def _scores(*runs, L=128):
    """Scores of 0 everywhere and given (start, stop, peak) runs at 1..2."""
    s = np.zeros(L)
    for a, b, p in runs:
        s[a:b] = 1.0
        s[p] = 2.0
    return s


def test_loc_frames_share_noise_and_positions_across_cells():
    fr = LOC.loc_frames(30, widths=(25, 60), snrs=(15.0, 25.0))
    assert fr.cells == [(25, 15.0), (25, 25.0), (60, 15.0), (60, 25.0)]
    n = 30
    noise = fr.raw - fr.hill
    for c in range(1, 4):
        np.testing.assert_allclose(noise[c * n:(c + 1) * n], noise[:n], atol=1e-12)
        np.testing.assert_array_equal(fr.pos[c * n:(c + 1) * n], fr.pos[:n])
    assert fr.pos.min() >= 32 and fr.pos.max() <= 95
    # Peak-matched: the hill's maximum is the labelled peak amplitude, at the centre bin.
    i = np.arange(len(fr))
    np.testing.assert_allclose(fr.hill.max(1), np.sqrt(10 ** (fr.snr / 10)), rtol=0.01)
    assert np.all(np.abs(fr.hill.argmax(1) - fr.pos) <= 1)
    assert np.all((fr.hill > 0).sum(1) == fr.width - 2)  # Hann endpoints are zero
    np.testing.assert_allclose(fr.energy, (fr.hill**2).sum(1))
    assert np.array_equal(fr.frame[i], np.tile(np.arange(n), 4))


def test_footprint_radius():
    assert list(LOC.footprint_radius(np.array([25, 40, 60]), 3)) == [15, 23, 33]
    assert list(LOC.footprint_radius(np.array([25, 40, 60]), 12)) == [24, 32, 42]


def test_outcome_classes():
    c, r, tol = 60, 15, 3
    s = np.stack([
        _scores((57, 64, 61)),                    # one detection at +1: eligible
        _scores((60, 62, 60), (70, 72, 71)),      # +0 and +11: split
        _scores((66, 70, 68)),                    # only +8: displaced
        _scores((64, 68, 66), (70, 74, 72)),      # +6, +12, none near: displaced and split
        _scores((10, 12, 11)),                    # far away only: missed, one extra
        _scores((58, 62, 60), (90, 92, 91)),      # near + outside footprint: eligible, one extra
    ])
    o = LOC.outcome(s, 1.5 - 1.0, np.full(6, c), np.full(6, r), tol)
    assert list(o["eligible"]) == [True, False, False, False, False, True]
    assert list(o["split"]) == [False, True, False, True, False, False]
    assert list(o["displaced"]) == [False, False, True, True, False, False]
    assert list(o["missed"]) == [False, False, False, False, True, False]
    assert list(o["extra"]) == [0, 1, 1, 2, 1, 1]


def test_torch_rule_matches_numpy_rule():
    rs = np.random.RandomState(0)
    s = np.cumsum(rs.normal(size=(400, 128)), axis=1) * 0.3  # smooth-ish random runs
    s[:20, 50:53] = 5.0  # ties inside a run: one detection
    centre = rs.randint(32, 96, size=400)
    radius = LOC.footprint_radius(rs.choice([25, 40, 60], size=400), 3)
    thr = float(np.median(s))
    o = LOC.outcome(s, thr, centre, radius, 3)
    task = LOC.LocTask("split", s, np.ones(400), pos=centre, radius=radius, tol=3)
    masks = task.masks("cpu")
    st = torch.tensor(s)
    for kind, key in (("displace", "displaced"), ("split", "split")):
        got = LOC.torch_success(kind, st, thr, 1e-9, masks).numpy()
        np.testing.assert_array_equal(got, o[key])
    det = LOC.detection_bins(st, thr).numpy()
    from rflvuls.scoring import extract
    df, dp = extract(s, thr)
    ref = np.zeros_like(det)
    ref[df, dp] = True
    np.testing.assert_array_equal(det, ref)


def test_surrogates_vanish_exactly_on_success():
    L, c, tol, r = 128, 60, 3, 15
    task = LOC.LocTask("displace", np.zeros((3, L)), np.ones(3), pos=np.full(3, c), radius=np.full(3, r), tol=tol)
    near, ring, foot = task.masks("cpu")
    s = torch.tensor(np.stack([_scores((57, 64, 60)), _scores((66, 70, 68)),
                               _scores((56, 59, 57), (61, 66, 63))]))
    thr, kap = 0.5, 0.01
    d = LOC.displace_loss(s, thr, kap, near, ring)
    sp = LOC.split_loss(s, thr, kap, foot)
    assert d[0] > 0 and d[1] == 0  # eligible -> not displaced; displaced -> zero loss
    assert sp[0] > 0 and sp[2] == 0  # one run -> positive; two runs in footprint -> zero
    x = s.clone().requires_grad_(True)
    (LOC.displace_loss(x, thr, kap, near, ring).sum() + LOC.split_loss(x, thr, kap, foot).sum()).backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def _ca_detector(tol=3):
    cal = make_frames(2000, seed=3000)
    thr = calibrate(cfar_scores(cal.x, "ca", 15, 16), cal, 1e-3, tol)
    return M.Detector("ca", "cfar", thr, params=("ca", 15, 16), device="cpu")


def test_install_keeps_check3_behaviour():
    det = _ca_detector(12)
    off = M.off_samples(2, n_frames=200)
    before = M.flipped(det, off, off.raw)
    LOC.install()
    LOC.install()  # idempotent
    np.testing.assert_array_equal(M.flipped(det, off, off.raw), before)
    assert M.flipped is LOC._flipped and LOC._ORIG["flipped"] is not LOC._flipped


def test_min_norm_finds_verified_displace_and_split():
    """Tiny end-to-end run on CA-CFAR: structured bound + check 3's PGD binary search."""
    LOC.install()
    det = _ca_detector()
    fr = LOC.loc_frames(40, widths=(40,), snrs=(20.0,))
    args = SimpleNamespace(steps=30, restarts=2, bisect=4)
    gen = torch.Generator().manual_seed(0)
    for kind in LOC.KINDS:
        task = LOC.make_task(kind, fr)
        o = LOC.outcome(det.np_scores(task.raw), det.threshold, task.pos, task.radius, task.tol)
        rows = np.flatnonzero(o["eligible"])[:4]
        assert rows.size == 4
        sub = task.subset(rows)
        assert not M.flipped(det, sub, sub.raw).any()  # eligible frames are not yet displaced/split
        up = LOC.structured(det, sub)
        r = M.min_norm(det, sub, up, args, gen)
        assert np.isfinite(r["norm"]).all(), kind
        assert np.all(r["norm"] <= up["norm"] + 1e-9)
        assert M.flipped(det, sub, sub.raw + r["delta"]).all(), kind  # re-verified exactly
        np.testing.assert_allclose(np.linalg.norm(r["delta"], axis=1), r["norm"], rtol=1e-9)
