import numpy as np

from rflvuls.cfar import VARIANTS, cfar_scores
from rflvuls.data import Frames, make_frames
from rflvuls.scoring import calibrate, evaluate, extract


def test_make_frames_matches_upstream_generator():
    from rflego.data.generator import generate_sequence

    frames = make_frames(20, seed=7)
    np.random.seed(7)
    for i in range(20):
        seq, labels = generate_sequence()
        np.testing.assert_array_equal(frames.x[i], seq)
        np.testing.assert_array_equal(frames.labels[i], labels)
    assert set(frames.target_width) <= set(range(20, 30))
    assert frames.target_pos.size == int(frames.labels.sum())


def _single(scores_row, pos):
    x = np.asarray([scores_row], dtype=np.float64)
    return x, Frames(x=x.astype(np.float32), labels=np.zeros_like(x, dtype=np.float32),
                     target_frame=np.array([0]), target_pos=np.array([pos]),
                     target_snr_db=np.array([20.0]), target_width=np.array([25]))


def test_extract_merges_runs_and_takes_peak():
    s = np.zeros((2, 10))
    s[0, 2:5] = [0.6, 0.9, 0.7]
    s[1, 8] = 0.95
    f, p = extract(s, 0.5)
    assert list(zip(f, p)) == [(0, 3), (1, 8)]


def test_evaluate_hits_and_false_alarms():
    row = np.zeros(20)
    row[5] = 1.0   # within tol of target at 6 -> hit
    row[15] = 1.0  # far from target -> false alarm
    s, fr = _single(row, 6)
    r = evaluate(s, fr, 0.5, tol=1)
    assert r.hits.tolist() == [True]
    assert r.n_false_alarms == 1


def test_cfar_flags_peak_not_flat_noise():
    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 0.1, size=(1, 128))
    x[0, 64] = 1.0
    for v in VARIANTS:
        s = cfar_scores(x, v, guard=4, train=8)
        assert np.argmax(s[0]) == 64
        assert np.all(np.isfinite(s))


def test_calibration_meets_target_far():
    fr = make_frames(500, seed=1)
    s = cfar_scores(fr.x, "ca", 15, 8)
    thr = calibrate(s, fr, 1e-3, tol=3)
    assert evaluate(s, fr, thr, tol=3).false_alarm_rate <= 1e-3
