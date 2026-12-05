from pathlib import Path

import numpy as np
import pytest
import torch

from rflvuls import step4_torch as T
from rflvuls.cfar import cfar_scores
from rflvuls.data import _minmax, make_empty_frames, make_frames, robust_scale
from rflvuls.gate import rflego_scores

MODEL = Path(__file__).resolve().parents[1] / "models" / "seed0.pt"
NOISE_MODEL = Path(__file__).resolve().parents[1] / "models" / "noise" / "seed0.pt"
CELLS = [("ca", 15, 4), ("go", 15, 8), ("so", 15, 8), ("os", 15, 8), ("ca", 22, 16), ("os", 18, 4)]


def _rel(a, b):
    return np.max(np.abs(a - b) / (np.abs(b) + 1.0))


def test_torch_scaling_matches_numpy():
    fr = make_frames(100, seed=11)
    raw = torch.tensor(fr.raw)
    np.testing.assert_allclose(T.minmax(raw).numpy(), fr.x, atol=1e-6)
    np.testing.assert_allclose(T.robust(raw).numpy(), robust_scale(fr.raw), atol=1e-5)
    e = make_empty_frames(50, seed=12)  # odd/even median logic on pure noise
    np.testing.assert_allclose(T.robust(torch.tensor(e.raw)).numpy(), robust_scale(e.raw), atol=1e-5)


@pytest.mark.parametrize("cell", CELLS)
def test_torch_cfar_matches_numpy_including_edges(cell):
    fr = make_frames(100, seed=13)
    ref = cfar_scores(fr.x, *cell)
    for dtype in (torch.float64, torch.float32):
        got = T.CFAR(*cell, 128, "cpu")(T.minmax(torch.tensor(fr.raw, dtype=dtype))).numpy()
        assert _rel(got, ref) < 1e-5, (cell, dtype)


@pytest.mark.skipif(not MODEL.exists(), reason="committed model missing")
@pytest.mark.parametrize("path,scaler", [(MODEL, "minmax"), (NOISE_MODEL, "robust")])
def test_torch_rflego_matches_gate_scores(path, scaler):
    from rflvuls.step4_margin import load_detector_model

    model, recipe = load_detector_model(path, "cpu")
    assert {"minmax": "paper", "robust": "noise"}[scaler] == recipe
    fr = make_frames(64, seed=14)
    x = _minmax(fr.raw) if scaler == "minmax" else robust_scale(fr.raw)
    ref = rflego_scores(model, x, "cpu")
    got = T.Pipeline("m", scaler, T.RFLegoScorer(model), 0.0)(torch.tensor(fr.raw, dtype=torch.float32))
    assert np.max(np.abs(got.detach().numpy() - ref)) < 1e-4  # float32 logits of order 10


@pytest.mark.skipif(not (torch.backends.mps.is_available() and MODEL.exists()), reason="needs MPS")
def test_mps_gradients_match_cpu():
    from rflvuls.step4_margin import load_detector_model

    raw = make_frames(8, seed=15).raw
    grads = {}
    for dev in ("cpu", "mps"):
        model, _ = load_detector_model(MODEL, dev)
        pipes = [T.Pipeline("lego", "minmax", T.RFLegoScorer(model), 0.0),
                 T.Pipeline("os", "minmax", T.CFAR("os", 15, 8, 128, dev), 0.0),
                 T.Pipeline("ca", "minmax", T.CFAR("ca", 15, 4, 128, dev), 0.0),
                 T.Pipeline("rob", "robust", T.RFLegoScorer(model), 0.0)]
        for p in pipes:
            x = torch.tensor(raw, dtype=torch.float32, device=dev, requires_grad=True)
            (p(x) * torch.linspace(-1, 1, 128, device=dev)).sum().backward()
            grads[(p.name, dev)] = x.grad.cpu().numpy()
    for name in ("lego", "os", "ca", "rob"):
        a, b = grads[(name, "cpu")], grads[(name, "mps")]
        assert np.max(np.abs(a - b)) <= 1e-3 * np.max(np.abs(a)) + 1e-6, name


def test_window_type_replay_reconstructs_raw_frames():
    from rflvuls.step4_margin import hill, window_types

    fr = make_frames(40, seed=8000)
    noise, meta = window_types(40, 8000)
    for i in range(40):
        rec = noise[i].copy()
        for p, w, typ, snr in meta[i]:
            rec += hill(p, w, typ, np.sqrt(10 ** (snr / 10)))
        np.testing.assert_allclose(rec, fr.raw[i], atol=1e-12)


def _cfar_detector(variant="ca", g=15, t=4):
    from rflvuls.step4_margin import Detector

    cal = make_frames(2000, seed=3000)
    from rflvuls.scoring import calibrate

    thr = calibrate(cfar_scores(cal.x, variant, g, t), cal, 1e-3, 12)
    return Detector(f"{variant}", "cfar", thr, params=(variant, g, t), device="cpu")


def test_flip_rule_and_cancellation():
    from rflvuls.step4_margin import flipped, off_samples

    det = _cfar_detector()
    task = off_samples(2, n_frames=200)
    clean = flipped(det, task, task.raw)
    removed = flipped(det, task, task.raw - task.hill)  # whole hill cancelled
    hi_snr = task.snr >= 20
    assert not clean[hi_snr].any()  # strong targets are detected
    assert removed[hi_snr].mean() >= 0.5


def test_min_norm_search_finds_verified_flips():
    """Tiny end-to-end run: structured bound + PGD binary search on CA-CFAR."""
    from types import SimpleNamespace

    from rflvuls.step4_margin import flipped, min_norm, off_samples, on_pool, structured_off, structured_on

    det = _cfar_detector()
    args = SimpleNamespace(steps=30, restarts=2, bisect=4)
    gen = torch.Generator().manual_seed(0)
    task = off_samples(1, n_frames=100)
    task = task.subset(np.flatnonzero(~flipped(det, task, task.raw))[:4])
    up = structured_off(det, task, [(15, 4)])
    r = min_norm(det, task, up, args, gen)
    assert r["unlimited_ok"].all() and np.isfinite(r["norm"]).all()
    assert np.all(r["norm"] <= up["norm"] + 1e-9)
    assert flipped(det, task, task.raw + r["delta"]).all()  # re-verified
    np.testing.assert_allclose(np.linalg.norm(r["delta"], axis=1), r["norm"], rtol=1e-9)

    pool = on_pool(30)
    pool = pool.subset(np.flatnonzero(~flipped(det, pool, pool.raw))[:4])
    up = structured_on(det, pool, steps=4, pos_step=8)
    r = min_norm(det, pool, up, args, gen)
    assert r["unlimited_ok"].all() and flipped(det, pool, pool.raw + r["delta"]).all()


@pytest.mark.skipif(not MODEL.exists(), reason="committed model missing")
def test_frozen_ssm_kernels_are_bit_identical():
    from rflvuls.step4_margin import load_detector_model

    fresh, _ = load_detector_model(MODEL, "cpu")
    frozen, _ = load_detector_model(MODEL, "cpu")
    T.freeze_ssm_kernels(frozen)
    x = make_frames(32, seed=16).x
    np.testing.assert_array_equal(rflego_scores(frozen, x, "cpu"), rflego_scores(fresh, x, "cpu"))
