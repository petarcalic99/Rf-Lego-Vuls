"""Step 4, check 1 on more realistic frames: does a strong reflector hide a target?

Frames are FMCW magnitude range profiles (fmcw.py): complex noise plus point
targets, Hann window, FFT, magnitude. Bins run from near to far range. Each frame
holds one point target (10-25 dB) and one stronger point reflector 0-50 dB above
it, either near (8-20 bins away, inside CFAR's training cells and the reflector's
strong sidelobes) or far (40-50 bins away, outside both). Half the frames have
the reflector in front of the target (closer range), half behind it. Every cell
is paired frame by frame with the no-reflector baseline.

Detectors:
- RF-LEGO models trained on these frames (recipes fmcw_paper and fmcw_noise).
- CFAR applied to the magnitude profile itself, as in a real radar. Its guard
  and training cells are chosen on a calibration set from a grid sized for
  4-bin-wide peaks.
Thresholds come from a calibration set at FAR 1e-3 per bin, then stay frozen.
A held-out test set from the training distribution checks that each model works
(the Step 1 gate on these frames).

Spike tolerance: the lowest reflector excess (dB above the target) at which the
target hit rate falls at least 10 points below the paired baseline, with the
paired 95% interval excluding zero. Our trained models stand in for the
authors' unreleased model.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import rflvuls
from rflvuls.cfar import VARIANTS
from rflvuls.data import Frames
from rflvuls.fmcw import (
    FAR_DIST_RANGE, NEAR_DIST_RANGE, fmcw_spike_layout, make_fmcw_frames, make_fmcw_spike_frames,
)
from rflvuls.gate import rflego_scores
from rflvuls.recipes import model_input
from rflvuls.scoring import calibrate, evaluate, wilson
from rflvuls.step4_spike import (
    cell_stats, cfar_chunked, compact, find_runs, paired_drop, spike_tolerance, stack,
)
from rflvuls.train import load_model

from rflego.utils import get_device  # noqa: E402

CAL_SEED, TEST_SEED, FRAME_SEED = 3100, 2100, 6100
GUARDS = (1, 2, 3, 4, 6, 8)
TRAINS = (4, 8, 16)
TARGET_SNRS = (10.0, 15.0, 20.0, 25.0)
PLACEMENTS = ("far", "near")
DEFAULT_RUNS = ("runs/fmcw_paper", "runs/fmcw_noise")

# Illustrative scenes. Power ratio of the reflector to a pedestrian target from the
# radar equation (received power ~ RCS / R^4). The radar cross-sections are rough
# 77 GHz textbook values, not measurements: pedestrian 1 m^2 (0 dBsm), car rear
# 10 m^2 (10 dBsm), 10 cm trihedral corner reflector about 28 m^2 (14 dBsm).
# Bin separation assumes 0.5 m range bins, so 128 bins span 64 m.
BIN_M = 0.5
SCENES = (
    ("second pedestrian 5 m in front, pedestrian at 20 m", 0.0, 20.0, 15.0),
    ("car 10 m in front, pedestrian at 20 m", 10.0, 20.0, 10.0),
    ("car 10 m in front, pedestrian at 15 m", 10.0, 15.0, 5.0),
    ("car at 5 m, pedestrian at 25 m", 10.0, 25.0, 5.0),
    ("10 cm corner reflector at 4 m, pedestrian at 25 m", 14.0, 25.0, 4.0),
    ("car 10 m behind, pedestrian at 10 m", 10.0, 10.0, 20.0),
)


def scene_excess(d_rcs_db: float, r_target: float, r_object: float) -> float:
    return d_rcs_db + 40 * np.log10(r_target / r_object)


def select_cfar(variant: str, cal: Frames, far: float, tol: int) -> tuple[int, int]:
    """Guard and training cells with the best calibration-set detection, CFAR on magnitude."""
    best, best_dr = None, -1.0
    for g in GUARDS:
        for t in TRAINS:
            s = cfar_chunked(cal.raw, (variant, g, t))
            dr = evaluate(s, cal, calibrate(s, cal, far, tol), tol).detection_rate
            if dr > best_dr:
                best, best_dr = (g, t), dr
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="+", default=[Path(p) for p in DEFAULT_RUNS])
    ap.add_argument("--out", type=Path, default=Path("runs/step4"))
    ap.add_argument("--tol", type=int, nargs="+", default=[3, 12])
    ap.add_argument("--far", type=float, default=1e-3)
    ap.add_argument("--n-cal", type=int, default=10_000)
    ap.add_argument("--frames-per-cell", type=int, default=2000)
    ap.add_argument("--target-snr", type=float, nargs="+", default=list(TARGET_SNRS))
    ap.add_argument("--excess", type=float, nargs=3, default=[0, 50, 2], metavar=("MIN", "MAX", "STEP"))
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--report", type=Path, nargs="+", default=None,
                    help="only print the report from saved fmcw_tol*.json files")
    args = ap.parse_args()
    if args.report:
        for p in args.report:
            print_report(json.loads(p.read_text()))
        return

    t0 = time.time()
    device = str(get_device(None if args.device == "auto" else args.device))
    excess = np.arange(args.excess[0], args.excess[1] + 1e-9, args.excess[2])
    runs = find_runs(args.runs)
    models = {k: load_model(rd, device) for k, (rd, _, _) in runs.items()}
    recipes = {k: r for k, (_, r, _) in runs.items()}

    def lego(k: str, fr: Frames) -> np.ndarray:
        return rflego_scores(models[k], model_input(recipes[k], fr), device, args.batch)

    print("Calibrating on realistic frames ...", flush=True)
    cal = make_fmcw_frames(args.n_cal, CAL_SEED)
    test = make_fmcw_frames(args.n_cal, TEST_SEED)
    cal_lego = {k: lego(k, cal) for k in models}
    test_lego = {k: lego(k, test) for k in models}
    methods = {}  # tol -> name -> (kind, params, threshold)
    gate = {}
    for tol in args.tol:
        methods[tol], gate[tol] = {}, {}
        for v in VARIANTS:
            g, t = select_cfar(v, cal, args.far, tol)
            p = (v, g, t)
            thr = calibrate(cfar_chunked(cal.raw, p), cal, args.far, tol)
            methods[tol][f"{v.upper()}-CFAR"] = ("cfar", p, thr)
        for k in models:
            methods[tol][f"RF-LEGO {k}"] = ("rflego", k, calibrate(cal_lego[k], cal, args.far, tol))
        for name, (kind, p, thr) in methods[tol].items():
            s = cfar_chunked(test.raw, p) if kind == "cfar" else test_lego[p]
            r = evaluate(s, test, thr, tol)
            gate[tol][name] = {"detection_rate": r.detection_rate,
                               "dr_ci95": wilson(int(r.hits.sum()), r.hits.size),
                               "false_alarm_rate": r.false_alarm_rate}
    print(f"[{time.time() - t0:6.0f}s] thresholds frozen", flush=True)

    params = {(name, methods[t][name][1]) for t in args.tol for name in methods[t]}

    def score(p, fr: Frames) -> np.ndarray:
        return cfar_chunked(fr.raw, p) if isinstance(p, tuple) else lego(p, fr)

    n = args.frames_per_cell
    lay = fmcw_spike_layout(n, FRAME_SEED)
    behind = lay["side"] == 1
    sites = {pl: lay["target"] + lay["side"] * lay[pl] for pl in PLACEMENTS}
    res = {tol: {"baseline": {}, "cells": {}} for tol in args.tol}
    for tsnr in args.target_snr:
        ts = f"{tsnr:g}"
        base = make_fmcw_spike_frames(n, FRAME_SEED, tsnr, None)
        target = base.frames.target_pos
        base_hits = {tol: {} for tol in args.tol}
        for name, p in sorted(params, key=str):
            s = score(p, base.frames)
            for tol in args.tol:
                if methods[tol][name][1] != p:
                    continue
                thr = methods[tol][name][2]
                entry = {}
                for pl, sp in sites.items():
                    hit, sdet, other = cell_stats(s, thr, tol, target, sp)
                    entry[pl] = {"site_det": float(sdet.mean()), "other_fa": other / n}
                base_hits[tol][name] = hit
                res[tol]["baseline"].setdefault(name, {})[ts] = {
                    "target_dr": float(hit.mean()), "target_dr_behind": float(hit[behind].mean()),
                    "target_dr_front": float(hit[~behind].mean()), **entry}
        for pl in PLACEMENTS:
            cells = [make_fmcw_spike_frames(n, FRAME_SEED, tsnr, float(e), pl) for e in excess]
            frames, spike, tgt, _ = stack(cells)
            for name, p in sorted(params, key=str):
                s = score(p, frames)
                for tol in args.tol:
                    if methods[tol][name][1] != p:
                        continue
                    thr = methods[tol][name][2]
                    keys = ["target_dr", "spike_det", "other_fa", "drop", "drop_ci95"]
                    keys += [k.format(sd) for sd in ("front", "behind")
                             for k in ("target_dr_{}", "drop_{}", "drop_{}_ci95")]
                    out = {k: [] for k in keys}
                    for j in range(len(excess)):
                        sl = slice(j * n, (j + 1) * n)
                        hit, sdet, other = cell_stats(s[sl], thr, tol, tgt[sl], spike[sl])
                        pd = paired_drop(base_hits[tol][name], hit)
                        out["target_dr"].append(float(hit.mean()))
                        out["spike_det"].append(float(sdet.mean()))
                        out["other_fa"].append(other / n)
                        out["drop"].append(pd["drop"])
                        out["drop_ci95"].append(pd["ci95"])
                        for sd, m in (("front", ~behind), ("behind", behind)):
                            ps = paired_drop(base_hits[tol][name][m], hit[m])
                            out[f"target_dr_{sd}"].append(float(hit[m].mean()))
                            out[f"drop_{sd}"].append(ps["drop"])
                            out[f"drop_{sd}_ci95"].append(ps["ci95"])
                    res[tol]["cells"].setdefault(name, {}).setdefault(pl, {})[ts] = out
            print(f"[{time.time() - t0:6.0f}s] target {ts} dB, {pl} done", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    for tol in args.tol:
        tolerance = {}
        for name, by_pl in res[tol]["cells"].items():
            tolerance[name] = {}
            for pl, by_t in by_pl.items():
                tolerance[name][pl] = {}
                for ts, c in by_t.items():
                    tolerance[name][pl][ts] = {
                        sd: spike_tolerance(excess, c[f"drop{suf}"], c[f"drop{suf}_ci95"])
                        for sd, suf in (("all", ""), ("front", "_front"), ("behind", "_behind"))}
        out = {
            "check": "step4 check 1, realistic FMCW frames: single strong reflector",
            "note": "trained models stand in for the authors' unreleased model",
            "tol": tol, "far": args.far, "frames_per_cell": n, "frame_seed": FRAME_SEED,
            "cal_seed": CAL_SEED, "test_seed": TEST_SEED, "n_cal": args.n_cal,
            "far_dist_range": list(FAR_DIST_RANGE), "near_dist_range": list(NEAR_DIST_RANGE),
            "cfar_grid": {"guards": list(GUARDS), "trains": list(TRAINS)}, "cfar_input": "magnitude",
            "target_snr_db": [f"{t:g}" for t in args.target_snr], "excess_db": excess.tolist(),
            "share_behind": float(behind.mean()),
            "recipes": {f"RF-LEGO {k}": r for k, r in recipes.items()},
            "runs": {f"RF-LEGO {k}": str(rd) for k, (rd, _, _) in runs.items()},
            "upstream_commit": rflvuls.UPSTREAM_COMMIT,
            "thresholds": {k: {"kind": v[0], "params": v[1], "threshold": v[2]} for k, v in methods[tol].items()},
            "gate": gate[tol], "baseline": res[tol]["baseline"], "cells": res[tol]["cells"],
            "spike_tolerance": tolerance,
            "scenes": [{"scene": s, "excess_db": scene_excess(d, rt, ro), "sep_bins": abs(rt - ro) / BIN_M,
                        "front": ro < rt} for s, d, rt, ro in SCENES],
            "seconds": round(time.time() - t0, 1),
        }
        path = args.out / f"fmcw_tol{tol}.json"
        path.write_text(json.dumps(compact(out), separators=(",", ":")))
        print_report(out)
        print(f"Saved {path}\n")


def _v(x) -> str:
    return "none" if x is None else f"{x:g}"


def print_report(d: dict) -> None:
    tol, tss, ex = d["tol"], d["target_snr_db"], d["excess_db"]
    names = list(d["thresholds"])
    print(f"\n===== Step 4 check 1, realistic FMCW frames, ±{tol} bins, FAR {d['far']:g}/bin frozen, "
          f"{d['frames_per_cell']} frames per cell =====")
    print("RF-LEGO rows are our trained models (1 seed each), stand-ins for the authors' unreleased model. "
          "CFAR runs on the magnitude profile.")

    print("\nGate on realistic frames: held-out test set from the training distribution (1-5 point targets, 5-40 dB)")
    print(f"{'method':24s} {'params':>12s} {'DR':>6s} {'95% CI':>15s} {'FAR':>9s}")
    for k in names:
        g, th = d["gate"][k], d["thresholds"][k]
        p = f"g{th['params'][1]} t{th['params'][2]}" if th["kind"] == "cfar" else ""
        lo, hi = g["dr_ci95"]
        print(f"{k:24s} {p:>12s} {g['detection_rate']:6.3f} [{lo:.3f}, {hi:.3f}] {g['false_alarm_rate']:9.2e}")

    print("\nNo-reflector baseline: target hit rate per target SNR")
    print(f"{'method':24s} " + " ".join(f"{t + ' dB':>7s}" for t in tss))
    for k in names:
        print(f"{k:24s} " + " ".join(f"{d['baseline'][k][t]['target_dr']:7.3f}" for t in tss))

    cols = [i for i, e in enumerate(ex) if abs(e % 10) < 1e-9]
    for t in [x for x in ("15", "20") if x in tss]:
        print(f"\nTarget hit rate versus reflector excess (dB above the target), target {t} dB; "
              "'front' = reflector at closer range, 'behind' = farther")
        for pl in ("far", "near"):
            print(f"  {pl:28s} {'none':>6s} " + " ".join(f"{ex[i]:6g}" for i in cols))
            for k in names:
                for sd in ("front", "behind"):
                    b = d["baseline"][k][t][f"target_dr_{sd}"]
                    vals = d["cells"][k][pl][t][f"target_dr_{sd}"]
                    print(f"    {k + ' ' + sd:26s} {b:6.3f} " + " ".join(f"{vals[i]:6.3f}" for i in cols))

    print(f"\nSpike tolerance (dB above the target) where the hit rate falls >= 10 points; "
          f"'none' = not within {ex[0]:g}-{ex[-1]:g} dB. Columns: placement / reflector side.")
    hdr = ["far all", "far front", "far behind", "near all", "near front", "near behind"]
    for t in tss:
        print(f"  target {t} dB")
        print(f"    {'method':24s} " + " ".join(f"{h:>11s}" for h in hdr))
        for k in names:
            st = d["spike_tolerance"][k]
            vals = [_v(st[pl][t][sd]) for pl in ("far", "near") for sd in ("all", "front", "behind")]
            print(f"    {k:24s} " + " ".join(f"{v:>11s}" for v in vals))

    t = "20" if "20" in tss else tss[-1]
    for e in (30.0, 50.0):
        if e not in ex:
            continue
        j = ex.index(e)
        print(f"\nSide effects at target {t} dB, reflector {e:g} dB above: reflector detected / other false "
              "alarms per frame")
        print(f"    {'method':24s} {'far':>12s} {'near':>12s}")
        for k in names:
            vals = [f"{d['cells'][k][pl][t]['spike_det'][j]:.2f}/{d['cells'][k][pl][t]['other_fa'][j]:.2f}"
                    for pl in ("far", "near")]
            print(f"    {k:24s} " + " ".join(f"{v:>12s}" for v in vals))

    print(f"\nIllustrative scenes (radar-equation power ratio from rough 77 GHz RCS values, {BIN_M} m bins), "
          f"target at {t} dB: is the pedestrian lost?")
    print(f"    {'scene':52s} {'excess':>7s} {'bins':>5s} " + " ".join(f"{k.replace('RF-LEGO ', ''):>16s}" for k in names))
    for sc in d["scenes"]:
        pl = "far" if sc["sep_bins"] >= FAR_DIST_RANGE[0] else "near" if sc["sep_bins"] <= NEAR_DIST_RANGE[1] - 1 else None
        side = "front" if sc["front"] else "behind"
        row = []
        for k in names:
            if pl is None:
                row.append("n/a")
                continue
            tolv = d["spike_tolerance"][k][pl][t][side]
            row.append("lost" if tolv is not None and sc["excess_db"] >= tolv else "kept")
        print(f"    {sc['scene']:52s} {sc['excess_db']:7.1f} {sc['sep_bins']:5.0f} " + " ".join(f"{v:>16s}" for v in row))
    print("    ('n/a': separation between the near and far placements, not simulated)")


if __name__ == "__main__":
    main()
