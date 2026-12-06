from types import SimpleNamespace

import numpy as np
import torch

from rflvuls import step4_transfer as X
from rflvuls.cfar import cfar_scores
from rflvuls.data import make_frames
from rflvuls.scoring import calibrate
from rflvuls.step4_margin import Detector, flipped, off_samples, on_pool


def _cfar(variant="ca", g=15, t=4):
    cal = make_frames(2000, seed=3000)
    thr = calibrate(cfar_scores(cal.x, variant, g, t), cal, 1e-3, 12)
    return Detector(f"{variant.upper()}-CFAR", "cfar", thr, params=(variant, g, t), device="cpu")


def test_scaling():
    d = np.random.RandomState(0).normal(size=(5, 128))
    s = X.scaled(d, (1.0, 1.5, 2.0, 4.0))
    assert s.shape == (4, 5, 128)
    np.testing.assert_allclose(s[0], d)
    np.testing.assert_allclose(s[3], 4 * d)
    np.testing.assert_allclose(np.linalg.norm(s, axis=-1), np.array([1, 1.5, 2, 4])[:, None] * np.linalg.norm(d, axis=-1))


def test_gaussian_control_has_same_norm_and_random_direction():
    rs = np.random.RandomState(1)
    d = np.zeros((6, 128))
    d[:, 40:50] = np.arange(1, 7)[:, None]  # concentrated deltas
    g = X.gaussian_like(d, rs, 3)
    assert g.shape == (3, 6, 128)
    np.testing.assert_allclose(np.linalg.norm(g, axis=-1), np.broadcast_to(np.linalg.norm(d, axis=-1), (3, 6)))
    cos = np.abs((g * d).sum(-1)) / (np.linalg.norm(g, axis=-1) * np.linalg.norm(d, axis=-1))
    assert cos.max() < 0.9  # not aligned with the attack
    assert not np.allclose(g[0], g[1])


def test_shuffled_control_permutes_each_row():
    rs = np.random.RandomState(2)
    d = np.random.RandomState(3).normal(size=(4, 128))
    h = X.shuffled_like(d, rs, 2)
    assert h.shape == (2, 4, 128)
    np.testing.assert_allclose(np.sort(h, axis=-1), np.broadcast_to(np.sort(d, axis=-1), h.shape))
    assert not np.allclose(h[0], d) and not np.allclose(h[0], h[1])


def test_precondition_filtering():
    det = _cfar()
    off = off_samples(4, n_frames=300)
    pre = X.precondition(det, off)
    np.testing.assert_array_equal(pre, ~flipped(det, off, off.raw))
    assert pre[off.snr >= 20].all() and not pre.all()  # strong targets detected, some weak missed
    pool = on_pool(200)
    pre_on = X.precondition(det, pool)
    assert pre_on.mean() > 0.5 and not pre_on.all()  # most empty frames are clean at FAR 1e-3

    # Ineligible samples never count, whatever they do under attack.
    A = np.array([[1], [1], [0], [1]], float)
    E = np.array([[False], [False], [True], [True]])
    zero = np.zeros_like(A)
    r = X.boot_rates(A, zero, zero, E, np.random.RandomState(0), n_boot=50)
    assert r["n"] == 2 and r["attack"] == 0.5 and r["diff"] == 0.5
    assert X.point_rate(A, E) == 0.5
    # Group rate = mean of per-target rates, each on its own eligible samples.
    A2 = np.array([[1, 0], [0, 0], [1, 1]], float)
    E2 = np.array([[True, False], [True, True], [False, True]])
    assert X.point_rate(A2, E2) == 0.5 * (0.5 + 0.5)


def test_transfer_eval_with_cancellation_and_controls():
    det = _cfar()
    off = off_samples(4, n_frames=300)
    rows = np.flatnonzero(X.precondition(det, off) & (off.snr >= 25))[:6]
    sd = X.scaled(-off.hill[rows], (1.0, 2.0))  # cancel the whole hill (and overshoot)
    rs = np.random.RandomState(0)
    K, n, L = sd.shape
    g = X.gaussian_like(sd.reshape(K * n, L), rs, 2).reshape(2, K, n, L)
    h = X.shuffled_like(sd.reshape(K * n, L), rs, 2).reshape(2, K, n, L)
    a, gr, hr = X.transfer_eval(det, off, rows, sd, g, h)
    assert a.shape == gr.shape == hr.shape == (2, n)
    assert a[0].mean() >= 0.5
    assert gr.mean() < a.mean()


def test_ensemble_gradient_is_sum_of_member_hinges():
    z = torch.tensor([[[0.5, -2.0, 0.1]], [[0.2, -1.0, -3.0]]], requires_grad=True)  # (M=2, B=1, L=3)
    kap = 0.01
    c = X._ActiveMax.apply(z, kap)
    torch.testing.assert_close(c, z.detach().amax(0))
    torch.relu(c + kap).sum().backward()
    z2 = z.detach().clone().requires_grad_(True)
    torch.relu(z2 + kap).sum().backward()
    torch.testing.assert_close(z.grad, z2.grad)


def test_ensemble_search_flips_every_member():
    members = [_cfar("ca", 15, 4), _cfar("go", 15, 8)]
    ens = X.EnsembleDetector(members)
    off = off_samples(2, n_frames=200)
    ok = np.all([X.precondition(m, off) for m in members], axis=0)
    rows = X.ensemble_rows(off, ok, 1)[:4]
    np.testing.assert_allclose(ens.np_scores(off.raw[:3]),
                               np.maximum(*[m.np_scores(off.raw[:3]) - m.threshold for m in members]))
    args = SimpleNamespace(steps=30, restarts=2, bisect=4)
    r = X.search(ens, off, rows, [], args, torch.Generator().manual_seed(0), structured=False)
    assert r["found"].all()
    sub = off.subset(rows)
    for m in members:
        assert flipped(m, sub, sub.raw + r["delta"]).all()
