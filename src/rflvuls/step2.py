"""Step 2: H1 (peak width) and H2 (empty frames) against the Step 1 thresholds.

Thresholds and CFAR settings are re-derived exactly as in the gate: the same
calibration set (seed 3000), selection grid, and false-alarm target. They are
then frozen and applied unchanged to the shifted inputs.

H1: one Hann probe per frame, alone in noise, at a random centre bin in 32-95.
    Widths 3-60 bins (training: 20-29); control is Hann 25. Peak SNR 0-25 dB,
    either peak-matched or energy-matched to the control. Every cell uses the
    same noise and positions, so cells differ only in the probe.
    Summary: SNR needed for 50% and 90% detection, and its shift from control.
H2: noise-only frames; every detection is a false alarm.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import rflvuls
from rflvuls.cfar import VARIANTS, cfar_scores
from rflvuls.data import CONTROL_WIDTH, make_empty_frames, make_frames, make_probe_frames
from rflvuls.gate import best_cfar, rflego_scores
from rflvuls.scoring import calibrate, evaluate, extract, wilson
from rflvuls.recipes import model_input, run_recipe
from rflvuls.train import load_model

from rflego.utils import get_device  # noqa: E402

WIDTHS = (3, 5, 9, 15, CONTROL_WIDTH, 40, 60)
PROBE_SEED = 4000
EMPTY_SEED = 5000


def snr_at(snrs: np.ndarray, dr: np.ndarray, level: float) -> float | None:
    """Lowest SNR where the detection-rate curve first reaches `level` (linear interpolation)."""
    above = np.flatnonzero(dr >= level)
    if above.size == 0:
        return None
    i = above[0]
    if i == 0:
        return float(snrs[0])
    s0, s1, d0, d1 = snrs[i - 1], snrs[i], dr[i - 1], dr[i]
    return float(s0 + (level - d0) * (s1 - s0) / (d1 - d0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--tol", type=int, nargs="+", default=[3, 12])
    ap.add_argument("--far", type=float, default=1e-3)
    ap.add_argument("--n-cal", type=int, default=10_000)
    ap.add_argument("--cal-seed", type=int, default=3000)
    ap.add_argument("--frames-per-cell", type=int, default=2000)
    ap.add_argument("--snr", type=float, nargs=3, default=[0, 25, 1], metavar=("MIN", "MAX", "STEP"))
    ap.add_argument("--widths", type=int, nargs="+", default=list(WIDTHS))
    ap.add_argument("--n-empty", type=int, default=20_000)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if CONTROL_WIDTH not in args.widths:
        ap.error(f"--widths must include the control width {CONTROL_WIDTH}")

    device = str(get_device(None if args.device == "auto" else args.device))
    snrs = np.arange(args.snr[0], args.snr[1] + 1e-9, args.snr[2])
    run_dirs = sorted(p for p in args.runs.glob("seed*") if (p / "best.pt").exists())
    if not run_dirs:
        raise SystemExit(f"no trained models in {args.runs}/seed*/best.pt")
    models = {rd.name: load_model(rd, device) for rd in run_dirs}
    recipes = {rd.name: run_recipe(rd) for rd in run_dirs}

    # ---- Freeze thresholds exactly as in the Step 1 gate -------------------
    print("Calibrating thresholds as in Step 1 ...", flush=True)
    cal = make_frames(args.n_cal, seed=args.cal_seed)
    cal_lego = {k: rflego_scores(m, model_input(recipes[k], cal), device) for k, m in models.items()}
    methods = {}  # tol -> {name: (kind, params, threshold)}
    for tol in args.tol:
        methods[tol] = {}
        for v in VARIANTS:
            g, t = best_cfar(v, cal, args.far, tol)
            thr = calibrate(cfar_scores(cal.x, v, g, t), cal, args.far, tol)
            methods[tol][f"{v.upper()}-CFAR"] = ("cfar", (v, g, t), thr)
        for k, s in cal_lego.items():
            methods[tol][f"RF-LEGO {k}"] = ("rflego", k, calibrate(s, cal, args.far, tol))

    def all_scores(fr, tol: int, cache: dict) -> dict[str, np.ndarray]:
        """Scores per method; `cache` shares work across tolerances for the same frames.

        CFAR always sees the min-max frame; each RF-LEGO model sees its recipe's input.
        """
        out = {}
        for name, (kind, p, _) in methods[tol].items():
            if kind == "cfar":
                if p not in cache:
                    cache[p] = cfar_scores(fr.x, *p)
                out[name] = cache[p]
            else:
                if p not in cache:
                    cache[p] = rflego_scores(models[p], model_input(recipes[p], fr), device)
                out[name] = cache[p]
        return out

    # ---- H2: empty frames --------------------------------------------------
    print(f"H2: {args.n_empty} empty frames ...", flush=True)
    empty = make_empty_frames(args.n_empty, seed=EMPTY_SEED)
    h2, cache = {}, {}
    for tol in args.tol:
        h2[tol] = {}
        for name, s in all_scores(empty, tol, cache).items():
            thr = methods[tol][name][2]
            df, _ = extract(s, thr)
            frames_hit = np.unique(df).size
            h2[tol][name] = {
                "false_alarm_rate": df.size / empty.x.size,
                "frames_with_false_alarm": frames_hit / len(empty),
                "frames_ci95": wilson(frames_hit, len(empty)),
            }

    # ---- H1: width sweep ---------------------------------------------------
    h1 = {tol: {} for tol in args.tol}
    for mode in ("peak", "energy"):
        for w in args.widths:
            print(f"H1: {mode}-matched width {w} ...", flush=True)
            for snr in snrs:
                fr = make_probe_frames(args.frames_per_cell, PROBE_SEED, w, snr, mode == "energy")
                cache = {}
                for tol in args.tol:
                    for name, s in all_scores(fr, tol, cache).items():
                        r = evaluate(s, fr, methods[tol][name][2], tol)
                        cell = h1[tol].setdefault(name, {}).setdefault(mode, {}).setdefault(
                            str(w), {"dr": [], "far": []})
                        cell["dr"].append(r.detection_rate)
                        cell["far"].append(r.false_alarm_rate)

    # ---- Summaries ---------------------------------------------------------
    for tol in args.tol:
        summary = {}
        for name, by_mode in h1[tol].items():
            summary[name] = {}
            for mode, by_w in by_mode.items():
                ctrl = by_w[str(CONTROL_WIDTH)]["dr"]
                c50, c90 = snr_at(snrs, np.array(ctrl), 0.5), snr_at(snrs, np.array(ctrl), 0.9)
                summary[name][mode] = {}
                for w, cell in by_w.items():
                    dr = np.array(cell["dr"])
                    s50, s90 = snr_at(snrs, dr, 0.5), snr_at(snrs, dr, 0.9)
                    summary[name][mode][w] = {
                        "snr50": s50, "snr90": s90,
                        "loss50_db": None if s50 is None or c50 is None else s50 - c50,
                        "loss90_db": None if s90 is None or c90 is None else s90 - c90,
                    }
        out = {
            "tol": tol, "far": args.far, "snr_db": snrs.tolist(), "widths": args.widths,
            "control_width": CONTROL_WIDTH, "frames_per_cell": args.frames_per_cell,
            "probe_seed": PROBE_SEED, "empty_seed": EMPTY_SEED, "n_empty": args.n_empty,
            "upstream_commit": rflvuls.UPSTREAM_COMMIT, "recipes": recipes,
            "thresholds": {k: {"kind": v[0], "params": v[1], "threshold": v[2]}
                           for k, v in methods[tol].items()},
            "h2": h2[tol], "h1_curves": h1[tol], "h1_summary": summary,
        }
        path = args.runs / f"step2_tol{tol}.json"
        path.write_text(json.dumps(out, indent=2))
        print_report(out)
        print(f"Saved {path}\n")


def _fmt(v: float | None) -> str:
    return "   >max" if v is None else f"{v:7.1f}"


def print_report(out: dict) -> None:
    tol = out["tol"]
    names = list(out["h2"])
    lego = [n for n in names if n.startswith("RF-LEGO")]
    print(f"\n===== tolerance ±{tol} bins, thresholds frozen at FAR {out['far']:g}/bin =====")

    print("\nH2: empty frames (calibrated false-alarm rate 1e-3 per bin)")
    print(f"{'method':18s} {'FA per bin':>11s} {'frames with a false alarm':>27s}")
    for n in names:
        r = out["h2"][n]
        lo, hi = r["frames_ci95"]
        print(f"{n:18s} {r['false_alarm_rate']:11.2e} {r['frames_with_false_alarm']:9.3f} [{lo:.3f}, {hi:.3f}]")

    for mode in ("peak", "energy"):
        print(f"\nH1 ({mode}-matched): SNR (dB) needed for 90% detection; control is width "
              f"{out['control_width']}. '>max' means never reached.")
        widths = [str(w) for w in out["widths"]]
        print(f"{'method':18s} " + " ".join(f"{'w' + w:>7s}" for w in widths))
        for n in [n for n in names if not n.startswith("RF-LEGO")]:
            row = out["h1_summary"][n][mode]
            print(f"{n:18s} " + " ".join(_fmt(row[w]["snr90"]) for w in widths))
        vals = []
        for w in widths:
            xs = [out["h1_summary"][n][mode][w]["snr90"] for n in lego]
            vals.append(None if any(x is None for x in xs) else float(np.mean(xs)))
        print(f"{'RF-LEGO mean':18s} " + " ".join(_fmt(v) for v in vals))
        spread = []
        for w in widths:
            xs = [out["h1_summary"][n][mode][w]["snr90"] for n in lego]
            spread.append(None if any(x is None for x in xs) else float(np.max(xs) - np.min(xs)))
        print(f"{'RF-LEGO seed range':18s} " + " ".join(_fmt(v) for v in spread))

    # Extra detections on single-target frames: a split object or a mislocated
    # detection shows up here, since every detection beyond ±tol of the probe
    # centre counts as a false alarm.
    snrs = out["snr_db"]
    k = min(range(len(snrs)), key=lambda i: abs(snrs[i] - 20))
    print(f"\nH1 (peak-matched) at {snrs[k]:g} dB: false alarms per frame, i.e. detections more than "
          f"±{tol} bins from the single target (calibrated level about {out['far'] * 128:.2f})")
    widths = [str(w) for w in out["widths"]]
    print(f"{'method':18s} " + " ".join(f"{'w' + w:>7s}" for w in widths))
    for n in [n for n in names if not n.startswith("RF-LEGO")]:
        c = out["h1_curves"][n]["peak"]
        print(f"{n:18s} " + " ".join(f"{c[w]['far'][k] * 128:7.3f}" for w in widths))
    vals = [float(np.mean([out["h1_curves"][n]["peak"][w]["far"][k] for n in lego])) * 128 for w in widths]
    print(f"{'RF-LEGO mean':18s} " + " ".join(f"{v:7.3f}" for v in vals))


if __name__ == "__main__":
    main()
