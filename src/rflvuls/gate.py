"""Step 1 reproduction gate: trained RF-LEGO detectors versus frozen CFAR.

1. Generate a calibration set and a held-out test set from the paper's distribution.
2. For each CFAR variant, pick guard and training cells on the calibration set only.
3. Calibrate every method's threshold to the same false-alarm rate on the calibration set.
4. Report detection and false-alarm rates on the test set, overall and by SNR.
The gate passes if every RF-LEGO seed detects more targets than CA-CFAR on the test set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import rflvuls
from rflvuls.cfar import VARIANTS, cfar_scores
from rflvuls.data import Frames, make_frames
from rflvuls.scoring import calibrate, evaluate, wilson
from rflvuls.recipes import model_input, run_recipe
from rflvuls.train import load_model

from rflego.utils import get_device  # noqa: E402

GUARDS = (15, 18, 22)  # must cover the half-width of a 30-bin training peak
TRAINS = (4, 8, 16)
SNR_BINS = (5, 10, 15, 20, 25, 30, 35, 40)


@torch.no_grad()
def rflego_scores(model: torch.nn.Module, x: np.ndarray, device: str, batch: int = 1024) -> np.ndarray:
    out = []
    for i in range(0, x.shape[0], batch):
        xb = torch.from_numpy(x[i : i + batch]).to(device).permute(1, 0)
        out.append(model(xb).permute(1, 0).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def summarize(name: str, scores_cal, scores_test, cal: Frames, test: Frames, far, tol) -> dict:
    thr = calibrate(scores_cal, cal, far, tol)
    r = evaluate(scores_test, test, thr, tol)
    k, n = int(r.hits.sum()), r.hits.size
    by_snr = {}
    for lo, hi in zip(SNR_BINS[:-1], SNR_BINS[1:]):
        sel = (test.target_snr_db >= lo) & (test.target_snr_db < hi)
        by_snr[f"{lo}-{hi}"] = float(r.hits[sel].mean()) if sel.any() else None
    return {
        "method": name, "threshold": thr,
        "detection_rate": r.detection_rate, "dr_ci95": wilson(k, n),
        "false_alarm_rate": r.false_alarm_rate, "dr_by_snr_db": by_snr,
    }


def best_cfar(variant: str, cal: Frames, far: float, tol: int) -> tuple[int, int]:
    best, best_dr = None, -1.0
    for g in GUARDS:
        for t in TRAINS:
            s = cfar_scores(cal.x, variant, g, t)
            dr = evaluate(s, cal, calibrate(s, cal, far, tol), tol).detection_rate
            if dr > best_dr:
                best, best_dr = (g, t), dr
    return best


def freeze_thresholds(cal: Frames, cal_lego: dict[str, np.ndarray], tols, far: float) -> dict:
    """Step 1 thresholds and CFAR cells, frozen for later steps.

    Returns {tol: {name: (kind, params, threshold)}}: per CFAR variant the guard and
    training cells chosen on `cal` and the threshold at `far`; per RF-LEGO model
    (scores on `cal` in `cal_lego`) its threshold at `far`.
    """
    methods = {}
    for tol in tols:
        methods[tol] = {}
        for v in VARIANTS:
            g, t = best_cfar(v, cal, far, tol)
            thr = calibrate(cfar_scores(cal.x, v, g, t), cal, far, tol)
            methods[tol][f"{v.upper()}-CFAR"] = ("cfar", (v, g, t), thr)
        for k, s in cal_lego.items():
            methods[tol][f"RF-LEGO {k}"] = ("rflego", k, calibrate(s, cal, far, tol))
    return methods


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--tol", type=int, nargs="+", default=[3, 12],
                    help="match tolerances in bins; the gate runs once per value")
    ap.add_argument("--far", type=float, default=1e-3, help="false alarms per bin")
    ap.add_argument("--n", type=int, default=10_000, help="frames per set")
    ap.add_argument("--cal-seed", type=int, default=3000)
    ap.add_argument("--test-seed", type=int, default=2000)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = str(get_device(None if args.device == "auto" else args.device))
    cal = make_frames(args.n, seed=args.cal_seed)
    test = make_frames(args.n, seed=args.test_seed)
    run_dirs = sorted(p for p in args.runs.glob("seed*") if (p / "best.pt").exists())
    lego_scores = {}
    for rd in run_dirs:
        model, recipe = load_model(rd, device), run_recipe(rd)
        lego_scores[rd.name] = (rflego_scores(model, model_input(recipe, cal), device),
                                rflego_scores(model, model_input(recipe, test), device))
    for tol in args.tol:
        run_gate(args, tol, cal, test, lego_scores)


def run_gate(args, tol: int, cal: Frames, test: Frames, lego_scores: dict) -> None:
    args.tol = tol
    rows = []

    for v in VARIANTS:
        g, t = best_cfar(v, cal, args.far, args.tol)
        row = summarize(
            f"{v.upper()}-CFAR (guard {g}, train {t})",
            cfar_scores(cal.x, v, g, t), cfar_scores(test.x, v, g, t), cal, test, args.far, args.tol,
        )
        row.update(kind="cfar", variant=v, guard=g, train=t)
        rows.append(row)

    for name, (s_cal, s_test) in lego_scores.items():
        row = summarize(f"RF-LEGO {name}", s_cal, s_test, cal, test, args.far, args.tol)
        row.update(kind="rflego", run=name)
        rows.append(row)

    ca = next(r for r in rows if r.get("variant") == "ca")
    lego = [r for r in rows if r["kind"] == "rflego"]
    passed = bool(lego) and all(r["detection_rate"] > ca["detection_rate"] for r in lego)

    print(f"\nTest set: {args.n} frames, {test.target_pos.size} targets, "
          f"tol ±{args.tol} bins, calibrated FAR {args.far:g}/bin\n")
    print(f"{'method':38s} {'DR':>6s} {'95% CI':>15s} {'FAR':>9s}")
    for r in rows:
        lo, hi = r["dr_ci95"]
        print(f"{r['method']:38s} {r['detection_rate']:6.3f} [{lo:.3f}, {hi:.3f}] "
              f"{r['false_alarm_rate']:9.2e}")
    if lego:
        drs = np.array([r["detection_rate"] for r in lego])
        print(f"\nRF-LEGO over {drs.size} seeds: mean DR {drs.mean():.3f}, sd {drs.std(ddof=0):.3f}")
    print("\nDetection rate by labelled SNR (dB):")
    print(f"{'method':38s} " + " ".join(f"{k:>6s}" for k in rows[0]["dr_by_snr_db"]))
    for r in rows:
        vals = " ".join(f"{v:6.3f}" if v is not None else "     -" for v in r["dr_by_snr_db"].values())
        print(f"{r['method']:38s} {vals}")
    print(f"\nGATE {'PASSED' if passed else 'FAILED'}: every RF-LEGO seed beats CA-CFAR = {passed}")

    out = {
        "passed": passed, "tol": args.tol, "far": args.far, "n": args.n,
        "cal_seed": args.cal_seed, "test_seed": args.test_seed,
        "upstream_commit": rflvuls.UPSTREAM_COMMIT, "rows": rows,
    }
    args.runs.mkdir(parents=True, exist_ok=True)
    path = args.runs / f"gate_tol{args.tol}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
