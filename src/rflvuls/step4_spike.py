"""Step 4, check 1: does one strong narrow spike suppress a real target's detection?

Every frame holds one 25-bin Hann target (peak SNR 10-25 dB) in noise, plus one
spike added to the RAW frame before any scaling, so each detector applies its
own scaling: CFAR always gets the min-max frame, each RF-LEGO model its recipe's
input. Spikes: a 1-bin delta and a 3-bin spike (np.hanning(5) nonzero bins),
peak SNR 0-60 dB, positive and negative. Placement: far (44-51 bins from the
target, outside every CFAR window) or near (16-31 bins, inside CFAR's training
cells). Control: a 25-bin Hann hill of the same peak height at the far placement.
One seed fixes noise, target centre and spike side and distances in every cell,
so every cell is paired with the no-spike baseline frame by frame.

Thresholds and CFAR cells are frozen exactly as in Steps 1-2 (calibration seed
3000, FAR 1e-3 per bin); nothing is recalibrated.

Per cell and method: target hit rate (a detection within +-tol of the target
centre), spike detection rate (within +-tol of the spike; not a target miss), and
other false alarms per frame. Spike tolerance: the lowest spike SNR at which the
target hit rate falls at least 10 points below the paired baseline, with the
paired 95% interval of the drop excluding zero.

Our trained models stand in for the authors' model, which was not released.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import rflvuls
from rflvuls.cfar import cfar_scores
from rflvuls.data import (
    FAR_DIST_RANGE, NEAR_DIST_RANGE, SPIKE_TARGET_WIDTH, Frames, make_frames, make_spike_frames,
    spike_layout,
)
from rflvuls.gate import freeze_thresholds, rflego_scores
from rflvuls.recipes import model_input, run_recipe
from rflvuls.scoring import extract
from rflvuls.train import load_model

from rflego.utils import get_device  # noqa: E402

TARGET_SNRS = (10.0, 15.0, 20.0, 25.0)
FRAME_SEED = 6000
DROP = 0.10  # a 10-point fall in target hit rate counts as suppression
CONFIGS = tuple(
    (kind, placement, sign)
    for kind, placements in (("delta", ("far", "near")), ("narrow3", ("far", "near")), ("hill25", ("far",)))
    for placement in placements
    for sign in (1, -1)
)
DEFAULT_RUNS = ("runs", "runs/widths", "runs/noise", "runs/widths_e200")


def config_name(kind: str, placement: str, sign: int) -> str:
    return f"{kind}/{placement}/{'+' if sign > 0 else '-'}"


def short_name(cfg: str) -> str:
    kind, placement, sign = cfg.split("/")
    return {"delta": "d1", "narrow3": "n3", "hill25": "h25"}[kind] + f" {placement}{sign}"


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def cell_stats(scores: np.ndarray, thr: float, tol: int, target: np.ndarray,
               spike: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Per frame: target hit and spike detected; plus the count of other detections.

    Uses the shared detection rule (scoring.extract). A target is hit if any
    detection lies within +-tol of its centre, as in scoring.evaluate.
    """
    n = scores.shape[0]
    df, dp = extract(scores, thr)
    near_t = np.abs(dp - target[df]) <= tol
    near_s = np.abs(dp - spike[df]) <= tol
    hit = np.zeros(n, dtype=bool)
    hit[df[near_t]] = True
    sdet = np.zeros(n, dtype=bool)
    sdet[df[near_s]] = True
    return hit, sdet, int(np.sum(~near_t & ~near_s))


def paired_drop(base: np.ndarray, cell: np.ndarray) -> dict:
    """Paired fall in hit rate, base minus cell, with a 95% normal interval.

    b: frames hit at baseline but missed with the spike; c: the reverse (McNemar
    discordant pairs). The drop is (b - c) / n.
    """
    n = base.size
    b = int(np.sum(base & ~cell))
    c = int(np.sum(~base & cell))
    d = (b - c) / n
    var = max((b + c) / n - d * d, 0.0) * n / max(n - 1, 1)
    half = 1.96 * np.sqrt(var / n)
    return {"drop": d, "ci95": [d - half, d + half], "b": b, "c": c}


def spike_tolerance(spike_snrs, drops, cis) -> float | None:
    """Lowest spike SNR where the drop is >= DROP and its interval excludes zero."""
    for s, d, (lo, _) in zip(spike_snrs, drops, cis):
        if d >= DROP and lo > 0:
            return float(s)
    return None


def stack(cells: list) -> tuple[Frames, np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate SpikeFrames cells into one Frames (for batched scoring)."""
    fr = [c.frames for c in cells]
    frames = Frames(
        x=np.concatenate([f.x for f in fr]), labels=np.concatenate([f.labels for f in fr]),
        target_frame=np.concatenate([f.target_frame for f in fr]),
        target_pos=np.concatenate([f.target_pos for f in fr]),
        target_snr_db=np.concatenate([f.target_snr_db for f in fr]),
        target_width=np.concatenate([f.target_width for f in fr]),
        raw=np.concatenate([f.raw for f in fr]),
    )
    return (frames, np.concatenate([c.spike_pos for c in cells]), frames.target_pos,
            np.concatenate([c.side for c in cells]))


def compact(obj):
    """Round floats to 6 significant digits for saving (results are rates over <= 2000 frames)."""
    if isinstance(obj, float):
        return float(f"{obj:.6g}")
    if isinstance(obj, dict):
        return {k: compact(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [compact(v) for v in obj]
    return obj


def cfar_chunked(x: np.ndarray, params: tuple, chunk: int = 4096) -> np.ndarray:
    """CFAR scores computed in frame chunks (each frame is independent) to bound memory."""
    return np.concatenate([cfar_scores(x[i:i + chunk], *params) for i in range(0, x.shape[0], chunk)])


def find_runs(dirs: list[Path]) -> dict[str, tuple[Path, str, str]]:
    """{model name: (run dir, recipe, group)}; group is the runs folder name ('runs' -> 'paper')."""
    out = {}
    for d in dirs:
        run_dirs = sorted(p for p in d.glob("seed*") if (p / "best.pt").exists())
        if not run_dirs:
            raise SystemExit(f"no trained models in {d}/seed*/best.pt")
        group = run_recipe(run_dirs[0]) if d.name == "runs" else d.name
        for rd in run_dirs:
            out[f"{group} {rd.name}"] = (rd, run_recipe(rd), group)
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="+", default=[Path(p) for p in DEFAULT_RUNS],
                    help="folders holding seed*/best.pt; one group per folder")
    ap.add_argument("--out", type=Path, default=Path("runs/step4"))
    ap.add_argument("--tol", type=int, nargs="+", default=[3, 12])
    ap.add_argument("--far", type=float, default=1e-3)
    ap.add_argument("--n-cal", type=int, default=10_000)
    ap.add_argument("--cal-seed", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=FRAME_SEED, help="Step 4 frame seed (6000+)")
    ap.add_argument("--frames-per-cell", type=int, default=2000)
    ap.add_argument("--target-snr", type=float, nargs="+", default=list(TARGET_SNRS))
    ap.add_argument("--spike-snr", type=float, nargs=3, default=[0, 60, 2], metavar=("MIN", "MAX", "STEP"))
    ap.add_argument("--batch", type=int, default=4096, help="frames per model forward pass")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--table-target-snr", type=float, nargs="+", default=[15.0, 20.0],
                    help="target SNRs printed as full detection-rate tables")
    ap.add_argument("--report", type=Path, nargs="+", default=None,
                    help="only print the report from saved spike_tol*.json files")
    ap.add_argument("--step2-results", type=Path, default=Path("results"),
                    help="folder with step2/ and step3/<group>/ results, for the baseline check")
    args = ap.parse_args()

    if args.report:
        for p in args.report:
            print_report(json.loads(p.read_text()), args.table_target_snr, args.step2_results)
        return

    t0 = time.time()
    device = str(get_device(None if args.device == "auto" else args.device))
    spike_snrs = np.arange(args.spike_snr[0], args.spike_snr[1] + 1e-9, args.spike_snr[2])
    runs = find_runs(args.runs)
    models = {k: load_model(rd, device) for k, (rd, _, _) in runs.items()}
    recipes = {k: r for k, (_, r, _) in runs.items()}
    groups: dict[str, list[str]] = {}
    for k, (_, _, g) in runs.items():
        groups.setdefault(g, []).append(f"RF-LEGO {k}")

    print(f"Calibrating thresholds as in Step 1 ({len(models)} models) ...", flush=True)
    cal = make_frames(args.n_cal, seed=args.cal_seed)
    cal_lego = {k: rflego_scores(m, model_input(recipes[k], cal), device, args.batch)
                for k, m in models.items()}
    methods = freeze_thresholds(cal, cal_lego, args.tol, args.far)
    names = list(methods[args.tol[0]])

    # CFAR cells are chosen per tolerance; score per distinct parameter set.
    params = {(name, methods[t][name][1]) for t in args.tol for name in names}

    n = args.frames_per_cell
    lay = spike_layout(n, args.seed)
    sites = {"far": lay["target"] + lay["side"] * lay["far"], "near": lay["target"] + lay["side"] * lay["near"]}
    cfgs = [config_name(*c) for c in CONFIGS]
    res = {tol: {"baseline": {}, "cells": {}} for tol in args.tol}
    # Far positive configs, CFAR: max relative change of the score at the target bin over
    # frames whose min-max minimum did not move, and the share of frames where it moved
    # (the spike landed on the noise minimum, which shifts the min-max offset).
    sanity_cfar: dict[str, dict] = {}
    right = lay["side"] == 1

    for tsnr in args.target_snr:
        ts = f"{tsnr:g}"
        base = make_spike_frames(n, args.seed, tsnr, None)
        target = base.frames.target_pos
        base_scores = {}
        base_hits = {tol: {} for tol in args.tol}
        for name, p in sorted(params, key=str):
            kind = "cfar" if isinstance(p, tuple) else "rflego"
            s = cfar_chunked(base.frames.x, p) if kind == "cfar" else rflego_scores(
                models[p], model_input(recipes[p], base.frames), device, args.batch)
            for tol in args.tol:
                if methods[tol][name][1] != p:
                    continue
                if kind == "cfar":
                    base_scores[(tol, name)] = s[np.arange(n), target]
                thr = methods[tol][name][2]
                entry = {}
                for site, sp in sites.items():
                    hit, sdet, other = cell_stats(s, thr, tol, target, sp)
                    entry[site] = {"site_det": float(sdet.mean()), "other_fa": other / n}
                base_hits[tol][name] = hit
                res[tol]["baseline"].setdefault(name, {})[ts] = {"target_dr": float(hit.mean()), **entry}
        print(f"[{time.time() - t0:6.0f}s] target {ts} dB baseline done", flush=True)

        for (kind, placement, sign), cfg in zip(CONFIGS, cfgs):
            cells = [make_spike_frames(n, args.seed, tsnr, float(ss), kind, placement, sign) for ss in spike_snrs]
            frames, spike, tgt, side = stack(cells)
            lo_moved = frames.raw.min(axis=1) != np.tile(base.frames.raw.min(axis=1), len(cells))
            for name, p in sorted(params, key=str):
                is_cfar = isinstance(p, tuple)
                s = cfar_chunked(frames.x, p) if is_cfar else rflego_scores(
                    models[p], model_input(recipes[p], frames), device, args.batch)
                for tol in args.tol:
                    if methods[tol][name][1] != p:
                        continue
                    thr = methods[tol][name][2]
                    out = {"target_dr": [], "spike_det": [], "other_fa": [], "drop": [], "drop_ci95": [],
                           "b": [], "c": [], "target_dr_right": [], "target_dr_left": [],
                           "drop_right": [], "drop_right_ci95": [], "drop_left": [], "drop_left_ci95": []}
                    for j in range(len(spike_snrs)):
                        sl = slice(j * n, (j + 1) * n)
                        hit, sdet, other = cell_stats(s[sl], thr, tol, tgt[sl], spike[sl])
                        pd = paired_drop(base_hits[tol][name], hit)
                        out["target_dr"].append(float(hit.mean()))
                        out["spike_det"].append(float(sdet.mean()))
                        out["other_fa"].append(other / n)
                        out["drop"].append(pd["drop"])
                        out["drop_ci95"].append(pd["ci95"])
                        out["b"].append(pd["b"])
                        out["c"].append(pd["c"])
                        # Split by side: spike right of the target (later bins) or left.
                        for sd, m in (("right", right), ("left", ~right)):
                            ps = paired_drop(base_hits[tol][name][m], hit[m])
                            out[f"target_dr_{sd}"].append(float(hit[m].mean()))
                            out[f"drop_{sd}"].append(ps["drop"])
                            out[f"drop_{sd}_ci95"].append(ps["ci95"])
                        if is_cfar and placement == "far" and sign > 0:
                            ref = base_scores[(tol, name)]
                            at = s[sl][np.arange(n), tgt[sl]]
                            rel = np.abs(at - ref) / np.maximum(np.abs(ref), 1e-12)
                            keep = ~lo_moved[sl]
                            e = sanity_cfar.setdefault(f"{name} tol{tol}", {"max_rel_change": 0.0,
                                                                            "frames_min_moved": 0, "frames": 0})
                            e["max_rel_change"] = max(e["max_rel_change"], float(rel[keep].max(initial=0.0)))
                            e["frames_min_moved"] += int((~keep).sum())
                            e["frames"] += n
                    res[tol]["cells"].setdefault(name, {}).setdefault(cfg, {})[ts] = out
            print(f"[{time.time() - t0:6.0f}s] target {ts} dB, {cfg} done", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    for tol in args.tol:
        tolerance = {}
        for name, by_cfg in res[tol]["cells"].items():
            tolerance[name] = {}
            for cfg, by_t in by_cfg.items():
                tolerance[name][cfg] = {}
                for ts, c in by_t.items():
                    i_max = int(np.argmax(c["drop"]))
                    tolerance[name][cfg][ts] = {
                        **{f"spike_tolerance_{sd}_db": spike_tolerance(spike_snrs, c[f"drop_{sd}"],
                                                                         c[f"drop_{sd}_ci95"])
                           for sd in ("right", "left")},
                        "spike_tolerance_db": spike_tolerance(spike_snrs, c["drop"], c["drop_ci95"]),
                        "max_drop": c["drop"][i_max], "max_drop_at_db": float(spike_snrs[i_max]),
                    }
        out = {
            "check": "step4 check 1: single-spike stability",
            "note": "trained models stand in for the authors' unreleased model",
            "tol": tol, "far": args.far, "frames_per_cell": n, "seed": args.seed,
            "cal_seed": args.cal_seed, "n_cal": args.n_cal, "drop_criterion": DROP,
            "target_width": SPIKE_TARGET_WIDTH, "far_dist_range": list(FAR_DIST_RANGE),
            "near_dist_range": list(NEAR_DIST_RANGE),
            "target_snr_db": [f"{t:g}" for t in args.target_snr], "spike_snr_db": spike_snrs.tolist(),
            "configs": cfgs, "groups": groups, "recipes": {f"RF-LEGO {k}": r for k, r in recipes.items()},
            "runs": {f"RF-LEGO {k}": str(rd) for k, (rd, _, _) in runs.items()},
            "upstream_commit": rflvuls.UPSTREAM_COMMIT,
            "thresholds": {k: {"kind": v[0], "params": v[1], "threshold": v[2]} for k, v in methods[tol].items()},
            "share_spike_right": float(right.mean()),
            "sanity_cfar_far_positive": {k: v for k, v in sanity_cfar.items() if k.endswith(f"tol{tol}")},
            "baseline": res[tol]["baseline"], "cells": res[tol]["cells"], "spike_tolerance": tolerance,
            "seconds": round(time.time() - t0, 1),
        }
        path = args.out / f"spike_tol{tol}.json"
        path.write_text(json.dumps(compact(out), separators=(",", ":")))
        print_report(out, args.table_target_snr, args.step2_results)
        print(f"Saved {path}\n")


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _tol_str(xs: list) -> str:
    """Seed range of spike tolerances; '>max' means no suppression on the grid."""
    vals = ["none" if x is None else f"{x:g}" for x in xs]
    if len(set(vals)) == 1:
        return vals[0]
    nums = [x for x in xs if x is not None]
    lo = f"{min(nums):g}"
    hi = "none" if any(x is None for x in xs) else f"{max(nums):g}"
    return f"{lo}-{hi}"


def _step2_ref(root: Path, group: str, tol: int) -> dict | None:
    p = root / "step2" / f"step2_tol{tol}.json" if group == "paper" else root / "step3" / group / f"step2_tol{tol}.json"
    return json.loads(p.read_text()) if p.exists() else None


def print_report(d: dict, table_tsnr, step2_root: Path) -> None:
    tol, cfgs, groups = d["tol"], d["configs"], d["groups"]
    snrs = d["spike_snr_db"]
    cfar = [k for k in d["thresholds"] if not k.startswith("RF-LEGO")]
    rows = [(c, [c]) for c in cfar] + [(g, ms) for g, ms in groups.items()]
    tss = d["target_snr_db"]
    print(f"\n===== Step 4 check 1 (single spike), ±{tol} bins, thresholds frozen at FAR {d['far']:g}/bin, "
          f"{d['frames_per_cell']} frames per cell =====")
    print("RF-LEGO rows are our trained models (stand-ins for the authors' unreleased model).")

    print("\nSanity 1: no-spike target hit rate here versus Step 2 width-25 peak-matched rate "
          "(different noise seed; RF-LEGO rows are seed means)")
    print(f"{'method':14s} " + " ".join(f"{t + ' dB':>15s}" for t in tss))
    for label, ms in rows:
        group = "paper" if label in cfar else label
        ref = _step2_ref(step2_root, group, tol)
        cells = []
        for t in tss:
            here = np.mean([d["baseline"][m][t]["target_dr"] for m in ms])
            s2 = None
            if ref is not None:
                try:
                    k = ref["snr_db"].index(float(t))
                    keys = [m if label in cfar else "RF-LEGO " + m.split(" ")[-1] for m in ms]
                    s2 = np.mean([ref["h1_curves"][key]["peak"]["25"]["dr"][k] for key in keys])
                except (ValueError, KeyError):
                    s2 = None
            cells.append(f"{here:.3f} / {'  -  ' if s2 is None else f'{s2:.3f}'}")
        print(f"{label:14s} " + " ".join(f"{c:>15s}" for c in cells))

    print("\nSanity 2: CFAR, far positive spike or hill (all far+ cells): max relative change of the "
          "score at the target bin versus no spike, over frames whose min-max minimum did not move "
          "(should be ~1e-6 or less); frames where the spike removed the noise minimum are counted apart")
    for k, v in d["sanity_cfar_far_positive"].items():
        print(f"  {k:22s} {v['max_rel_change']:.2e}   minimum moved in {v['frames_min_moved']} "
              f"of {v['frames']} frames")

    cols = [i for i, s in enumerate(snrs) if abs(s % 10) < 1e-9]
    for t in [f"{x:g}" for x in table_tsnr]:
        if t not in tss:
            continue
        print(f"\nTarget hit rate versus spike SNR, target {t} dB ('none' = paired no-spike baseline; "
              "RF-LEGO rows are seed means)")
        for cfg in cfgs:
            print(f"  {cfg:16s} {'none':>6s} " + " ".join(f"{snrs[i]:6g}" for i in cols))
            for label, ms in rows:
                base = np.mean([d["baseline"][m][t]["target_dr"] for m in ms])
                vals = [np.mean([d["cells"][m][cfg][t]["target_dr"][i] for m in ms]) for i in cols]
                print(f"    {label:14s} {base:6.3f} " + " ".join(f"{v:6.3f}" for v in vals))

    print(f"\nSpike tolerance (dB): lowest spike SNR where the target hit rate falls >= {d['drop_criterion']:.0%} "
          f"below the paired baseline; 'none' = not within {snrs[0]:g}-{snrs[-1]:g} dB. "
          "RF-LEGO rows give the seed range.")
    for t in tss:
        print(f"  target {t} dB")
        print(f"    {'method':14s} {'base':>5s} " + " ".join(f"{short_name(c):>10s}" for c in cfgs))
        for label, ms in rows:
            base = np.mean([d["baseline"][m][t]["target_dr"] for m in ms])
            vals = [_tol_str([d["spike_tolerance"][m][c][t]["spike_tolerance_db"] for m in ms]) for c in cfgs]
            print(f"    {label:14s} {base:5.2f} " + " ".join(f"{v:>10s}" for v in vals))

    print(f"\nSpike tolerance (dB) by side: spike right of the target (later range bins) / left of it "
          f"({d['share_spike_right']:.0%} of frames have the spike on the right). RF-LEGO: seed range.")
    for t in tss:
        print(f"  target {t} dB")
        print(f"    {'method':14s} " + " ".join(f"{short_name(c):>13s}" for c in cfgs))
        for label, ms in rows:
            vals = []
            for c in cfgs:
                r_ = _tol_str([d["spike_tolerance"][m][c][t]["spike_tolerance_right_db"] for m in ms])
                l_ = _tol_str([d["spike_tolerance"][m][c][t]["spike_tolerance_left_db"] for m in ms])
                vals.append(f"{r_}/{l_}")
            print(f"    {label:14s} " + " ".join(f"{v:>13s}" for v in vals))

    t = "20" if "20" in tss else tss[-1]
    for j, label_snr in ((snrs.index(30.0) if 30.0 in snrs else None, "30"),
                         (len(snrs) - 1, f"{snrs[-1]:g}")):
        if j is None:
            continue
        print(f"\nSide effects at target {t} dB, spike {label_snr} dB: spike detected rate / other false "
              "alarms per frame (seed means)")
        print(f"    {'method':14s} " + " ".join(f"{short_name(c):>12s}" for c in cfgs))
        for label, ms in rows:
            vals = []
            for c in cfgs:
                sd = np.mean([d["cells"][m][c][t]["spike_det"][j] for m in ms])
                fa = np.mean([d["cells"][m][c][t]["other_fa"][j] for m in ms])
                vals.append(f"{sd:.2f}/{fa:.2f}")
            print(f"    {label:14s} " + " ".join(f"{v:>12s}" for v in vals))


if __name__ == "__main__":
    main()
