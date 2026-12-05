"""Step 4, check 5: do the Step 3 retraining fixes (`widths`, `noise`) improve robustness?

Compares each fix with the paper recipe on checks 1-3, from saved results plus one
new check 3 run on the fix models (`rflv-step4-fixes margin ...`, a thin wrapper
around `rflv-step4-margin` that also keeps per-frame clean flags).

Verdict rule (research plan, Step 4 check 5). Margins are oriented so that larger
means harder to break. Per check, direction and tolerance:

  effect = median over units of (mean over fix seeds - mean over paper seeds)
  CI     = 95% bootstrap over units (frames/targets; check 1: cells, see below)
  spread = largest |median over units of (paper_i - paper_j)| over paper seed pairs

"improves" if CI > 0 and effect > spread; "worsens" if CI < 0 and -effect > spread;
otherwise "no clear difference". `widths` and `noise` have only 2 seeds each, so
verdicts are weak; `widths_e200` (1 seed, 200 epochs) is a side row.

Check 1 saved only per-cell detection-rate curves (2000 identical frames per cell for
every model), not per-frame hits, so it is compared at the seed level: units are the
cells (spike type x placement x target SNR 15-25 dB) of one sign, and the CI also
resamples each curve point from its saved paired-drop interval (normal approximation).

Our trained RF-LEGO models stand in for the authors' model, which was not released.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

FIXES = ("noise", "widths", "widths_e200")
BOOT_SEED, N_BOOT = 9500, 2000
INPUTS = Path("results/step4/fixes/inputs")
OUT = Path("results/step4/fixes")

# Check 1 (spike): tolerance grid and censoring.
DROP = 0.10
SPIKE_CENSOR_DB = 62.0  # no >=10-point drop up to 60 dB -> one grid step above
SPIKE_TSNR = ("15", "20", "25")
# Check 2 (empty scene): threshold grid -10..60 dB; -inf = margin 0, inf = none up to 60.
EMPTY_LO, EMPTY_HI = -12.0, 62.0
EMPTY_SHAPES = ("hann9", "hann25", "hann40", "step", "ramp", "ripple", "hump")
# Check 3 (margin): PGD "unlimited" budgets (dB) as in step4_margin; not found -> censored there.
MARGIN_HI = {"off": 30.0, "on": 40.0}
MARGIN_GROUPS = {
    "paper": ["RF-LEGO seed0", "RF-LEGO seed1"],
    "noise": ["RF-LEGO noise/seed0", "RF-LEGO noise/seed1"],
    "widths": ["RF-LEGO widths/seed0", "RF-LEGO widths/seed1"],
    "widths_e200": ["RF-LEGO widths_e200/seed0"],
}
CFAR = ("CA-CFAR", "GO-CFAR", "SO-CFAR", "OS-CFAR")


# --------------------------------------------------------------------------- #
# Verdict rule
# --------------------------------------------------------------------------- #
def rule(effect: float, ci: tuple[float, float], spread: float) -> str:
    """improves / worsens / no clear difference (larger margin = more robust)."""
    lo, hi = ci
    if lo > 0 and effect > spread:
        return "improves"
    if hi < 0 and -effect > spread:
        return "worsens"
    return "no clear difference"


def seed_spread(paper: np.ndarray, stat=np.median) -> float:
    """Largest |stat over units of (paper_i - paper_j)| over seed pairs; paper (k, ...units)."""
    if paper.shape[0] < 2:
        raise ValueError("seed spread needs at least two paper seeds")
    return float(max(abs(stat(paper[i] - paper[j])) for i, j in combinations(range(paper.shape[0]), 2)))


def compare(fix: np.ndarray, paper: np.ndarray, rs: np.random.RandomState, n_boot: int = N_BOOT,
            stat=np.median, fix_reps: np.ndarray | None = None, paper_reps: np.ndarray | None = None) -> dict:
    """Apply the verdict rule to paired margins.

    fix (kf, ...units), paper (kp, ...units): finite margins, larger = more robust, on the
    same units. The bootstrap resamples the LAST axis (frames, targets or cells; any other
    unit axes, e.g. shapes on the same frames, are resampled jointly) and takes `stat`
    over all units. Optional *_reps (B, k, ...units) replace the point values in bootstrap
    replicate b (check 1: parametric resampling of each curve).
    """
    fix, paper = np.asarray(fix, float), np.asarray(paper, float)
    if not (np.isfinite(fix).all() and np.isfinite(paper).all()):
        raise ValueError("margins must be finite (censor first)")
    n = fix.shape[-1]
    d = fix.mean(0) - paper.mean(0)
    effect = float(stat(d))
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rs.randint(0, n, size=n)
        f = fix if fix_reps is None else fix_reps[b % fix_reps.shape[0]]
        p = paper if paper_reps is None else paper_reps[b % paper_reps.shape[0]]
        boots[b] = stat((f.mean(0) - p.mean(0))[..., idx])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    spread = seed_spread(paper, stat)
    return {"effect": effect, "ci95": [float(lo), float(hi)], "spread": spread,
            "verdict": rule(effect, (lo, hi), spread),
            "per_fix_seed": [float(stat(f - paper.mean(0))) for f in fix],
            "n_units": int(np.prod(d.shape)), "n_fix_seeds": int(fix.shape[0]),
            "n_paper_seeds": int(paper.shape[0])}


def censor(x, lo: float, hi: float) -> np.ndarray:
    """-inf -> lo, +inf -> hi (censored margins; ties when both sides are censored alike)."""
    x = np.asarray(x, float).copy()
    x[np.isneginf(x)] = lo
    x[np.isposinf(x)] = hi
    return x


# --------------------------------------------------------------------------- #
# Check 1: single spike (seed level, per-cell curves)
# --------------------------------------------------------------------------- #
def spike_tolerance(snrs: np.ndarray, drop: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Lowest spike SNR with drop >= 10 points and its 95% interval above 0, vectorised.

    drop (..., J), se (J,) or broadcastable. Same rule as step4_spike.spike_tolerance;
    returns SPIKE_CENSOR_DB where it never happens.
    """
    ok = (drop >= DROP) & (drop - 1.96 * se > 0)
    first = np.where(ok.any(-1), ok.argmax(-1), -1)
    return np.where(first >= 0, np.asarray(snrs)[np.maximum(first, 0)], SPIKE_CENSOR_DB)


def check1(spike: dict, rs, n_boot: int = N_BOOT) -> dict:
    snrs = np.asarray(spike["spike_snr_db"], float)
    groups = spike["groups"]
    cfgs = spike["configs"]
    cells = [(c, t) for c in cfgs for t in SPIKE_TSNR]
    point, reps = {}, {}
    for g, names in groups.items():
        P = np.empty((len(names), len(cells)))
        R = np.empty((n_boot, len(names), len(cells)))
        for i, m in enumerate(names):
            for j, (c, t) in enumerate(cells):
                cell = spike["cells"][m][c][t]
                drop = np.asarray(cell["drop"], float)
                ci = np.asarray(cell["drop_ci95"], float)
                se = (ci[:, 1] - ci[:, 0]) / (2 * 1.96)
                P[i, j] = spike_tolerance(snrs, drop, se)
                saved = spike["spike_tolerance"][m][c][t]["spike_tolerance_db"]
                assert (saved is None and P[i, j] == SPIKE_CENSOR_DB) or saved == P[i, j], (m, c, t)
                R[:, i, j] = spike_tolerance(snrs, drop + se * rs.normal(size=(n_boot, snrs.size)), se)
        point[g], reps[g] = P, R

    out = {"unit": "spike tolerance, dB (lowest spike SNR with a >=10-point paired drop in target "
                   f"detection; {SPIKE_CENSOR_DB:g} = no such drop up to 60 dB)",
           "cells": [f"{c} @ {t} dB" for c, t in cells], "by_sign": {}, "by_cell": {},
           "group_means": {g: point[g].mean(0).tolist() for g in point},
           "censored_share": {g: float((point[g] == SPIKE_CENSOR_DB).mean()) for g in point}}
    for fix in FIXES:
        out["by_sign"][fix], out["by_cell"][fix] = {}, {}
        for sign in ("+", "-"):
            sel = np.array([c.endswith("/" + sign) for c, _ in cells])
            out["by_sign"][fix][sign] = compare(point[fix][:, sel], point["paper"][:, sel], rs, n_boot,
                                                fix_reps=reps[fix][:, :, sel], paper_reps=reps["paper"][:, :, sel])
        for j, (c, t) in enumerate(cells):
            f, p = point[fix][:, j], point["paper"][:, j]
            d_b = reps[fix][:, :, j].mean(1) - reps["paper"][:, :, j].mean(1)
            lo, hi = np.percentile(d_b, [2.5, 97.5])
            eff = float(f.mean() - p.mean())
            spread = float(p.max() - p.min())
            out["by_cell"][fix][f"{c} @ {t} dB"] = {
                "effect": eff, "ci95": [float(lo), float(hi)], "spread": spread,
                "verdict": rule(eff, (lo, hi), spread), "fix": f.tolist(), "paper": p.tolist()}
    return out


# --------------------------------------------------------------------------- #
# Check 2: empty scene (per-frame thresholds)
# --------------------------------------------------------------------------- #
def check2(npz, groups: dict[str, list[str]], rs, n_boot: int = N_BOOT) -> dict:
    out = {"unit": "weakest disturbance peak SNR (dB) creating a detection on an empty frame; "
                   f"margin 0 (-inf) -> {EMPTY_LO:g}, none up to 60 dB (inf) -> {EMPTY_HI:g}",
           "by_shape": {}, "pooled": {}, "margin0_share": {}, "margin0_verdict": {}}
    for tol in ("12", "3"):
        for mode in ("local", "any"):
            key = f"tol{tol}/{mode}"
            shapes = [s for s in EMPTY_SHAPES if f"tol{tol}/{s}/{mode}/paper/seed0" in npz]
            raw = {g: np.stack([np.stack([npz[f"tol{tol}/{s}/{mode}/{m}"] for s in shapes]) for m in names])
                   for g, names in groups.items()}  # (k, S, n)
            val = {g: censor(v, EMPTY_LO, EMPTY_HI) for g, v in raw.items()}
            m0 = {g: np.isneginf(v).astype(float) for g, v in raw.items()}
            out["margin0_share"][key] = {g: {s: [float(x) for x in m0[g][:, i].mean(-1)]
                                             for i, s in enumerate(shapes)} for g in groups}
            out["by_shape"][key], out["pooled"][key], out["margin0_verdict"][key] = {}, {}, {}
            for fix in FIXES:
                out["pooled"][key][fix] = compare(val[fix], val["paper"], rs, n_boot)
                out["margin0_verdict"][key][fix] = compare(-m0[fix], -m0["paper"], rs, n_boot, stat=np.mean)
                out["by_shape"][key][fix] = {s: compare(val[fix][:, i], val["paper"][:, i], rs, n_boot)
                                             for i, s in enumerate(shapes)}
    return out


# --------------------------------------------------------------------------- #
# Check 3: minimum-L2 margin (new run on the fix models + saved CFAR margins)
# --------------------------------------------------------------------------- #
def _margins(run: dict, kind: str, name: str) -> np.ndarray:
    """Per-sample margin (dB); nan = not attacked; +inf = attacked but no flip found."""
    key = "margin_re_target_db" if kind == "off" else "margin_re_noise_db"
    v = np.array([np.nan if x is None else x for x in run[kind]["samples"][key][name]], float)
    pf = run.get("per_frame")
    if pf is not None:
        attacked = np.asarray(pf[f"{kind}_attacked"][name], bool)
        v[attacked & np.isnan(v)] = np.inf
    return v


def check3(new: dict, saved: dict, rs, n_boot: int = N_BOOT) -> dict:
    pf = new["per_frame"]
    out = {"unit": {"off": "dB re the target's own energy (0 dB = cancel the whole hill)",
                    "on": "dB re one bin's noise variance (0.5)"},
           "off": {}, "on": {}, "on_margin0": {}, "vs_cfar": {"off": {}, "on": {}},
           "margin0_share": {}, "medians": {"off": {}, "on": {}}, "reproduction": {}}
    for kind in ("off", "on"):
        m = {n: _margins(new, kind, n) for g in MARGIN_GROUPS.values() for n in g}
        for fix in FIXES:
            names = MARGIN_GROUPS[fix] + MARGIN_GROUPS["paper"]
            common = np.all(np.stack([~np.isnan(m[n]) for n in names]), axis=0)
            stack = {g: censor(np.stack([m[n][common] for n in MARGIN_GROUPS[g]]), -np.inf, MARGIN_HI[kind])
                     for g in (fix, "paper")}
            r = compare(stack[fix], stack["paper"], rs, n_boot)
            r["not_found"] = {n: int(np.isposinf(m[n][common]).sum()) for n in names}
            out[kind][fix] = r
        # Group medians on the set attacked for every RF-LEGO model in this run.
        allc = np.all(np.stack([~np.isnan(v) for v in m.values()]), axis=0)
        out["medians"][kind] = {"n": int(allc.sum()),
                                **{n: float(np.median(censor(v[allc], -np.inf, MARGIN_HI[kind]))) for n, v in m.items()}}
        # Versus the saved CFAR margins (identical samples), informative only.
        sv = {c: _margins(saved, kind, c) for c in CFAR}
        for g in ("paper",) + FIXES:
            out["vs_cfar"][kind][g] = {}
            gm = np.stack([m[n] for n in MARGIN_GROUPS[g]])
            for c in CFAR:
                ok = np.all(~np.isnan(gm), axis=0) & ~np.isnan(sv[c]) & np.isfinite(sv[c])
                d = censor(gm[:, ok], -np.inf, MARGIN_HI[kind]).mean(0) - sv[c][ok]
                b = [np.median(d[rs.randint(0, d.size, d.size)]) for _ in range(n_boot)]
                out["vs_cfar"][kind][g][c] = {"median": float(np.median(d)),
                                              "ci95": [float(x) for x in np.percentile(b, [2.5, 97.5])],
                                              "n": int(d.size)}
        # Same model, same samples: saved run versus this run (PGD randomness, attacked set).
        for n in ("RF-LEGO seed0", "RF-LEGO seed1", "RF-LEGO noise/seed0"):
            a, b_ = m[n], _margins(saved, kind, n)
            ok = np.isfinite(a) & np.isfinite(b_)
            out["reproduction"].setdefault(kind, {})[n] = {
                "n": int(ok.sum()), "median_new_minus_saved": float(np.median(a[ok] - b_[ok])),
                "median_abs_diff": float(np.median(np.abs(a[ok] - b_[ok])))}
    fired = {n: np.asarray(pf["on_fired_clean"][n], float) for g in MARGIN_GROUPS.values() for n in g}
    out["margin0_share"] = {n: float(v.mean()) for n, v in fired.items()}
    out["margin0_share"].update({c: saved["on"]["margin0_share"][c]["share"] for c in CFAR})
    for fix in FIXES:
        f = -np.stack([fired[n] for n in MARGIN_GROUPS[fix]])
        p = -np.stack([fired[n] for n in MARGIN_GROUPS["paper"]])
        out["on_margin0"][fix] = compare(f, p, rs, n_boot, stat=np.mean)
    return out


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _v(r: dict, unit: str = "dB", scale: float = 1.0) -> str:
    seeds = ", ".join(f"{x * scale:+.1f}" for x in r["per_fix_seed"])
    return (f"{r['effect'] * scale:+6.1f} {unit} [{r['ci95'][0] * scale:+.1f}, {r['ci95'][1] * scale:+.1f}], "
            f"spread {r['spread'] * scale:.1f}, per fix seed {seeds} (n={r['n_units']}) -> {r['verdict']}")


def summary_lines(v: dict) -> list[str]:
    """One verdict line per fix, check and direction (tolerance ±12; ±3 where saved)."""
    c1, c2, c3 = v["check1"], v["check2"], v["check3"]
    lines = []
    for fix in FIXES:
        tag = f"{fix:11s}"
        for tol in ("12", "3"):
            for sign in ("+", "-"):
                lines.append(f"{tag} check 1 spike {sign} (±{tol}): {_v(c1[tol]['by_sign'][fix][sign])}")
        for tol in ("12", "3"):
            for mode in ("local", "any"):
                key = f"tol{tol}/{mode}"
                vs = [r["verdict"] for r in c2["by_shape"][key][fix].values()]
                counts = f"; shapes {vs.count('improves')}+/{vs.count('worsens')}-/{vs.count('no clear difference')}="
                lines.append(f"{tag} check 2 on/{mode} (±{tol}): {_v(c2['pooled'][key][fix])}{counts}")
            lines.append(f"{tag} check 2 margin-0 share, any (±{tol}): "
                         f"{_v(c2['margin0_verdict'][f'tol{tol}/any'][fix], 'pts', 100)}")
        lines.append(f"{tag} check 3 off (±12): {_v(c3['off'][fix])}")
        lines.append(f"{tag} check 3 on, attacked (±12): {_v(c3['on'][fix])}")
        lines.append(f"{tag} check 3 on, margin-0 share (±12): {_v(c3['on_margin0'][fix], 'pts', 100)}")
    return lines


def report(v: dict) -> str:
    L = []
    p = L.append
    p("===== Step 4 check 5: do the Step 3 fixes (widths, noise) improve robustness vs the paper recipe? =====")
    p("Our trained RF-LEGO models stand in for the authors' model, which was not released.")
    p("Rule: improves if the 95% CI of the median paired (fix - paper) margin difference excludes 0 AND the")
    p("effect exceeds the paper seeds' seed-to-seed spread; worsens likewise with the opposite sign.")
    p("Positive = fix harder to break. CAVEAT: widths and noise have 2 seeds each, so verdicts are weak;")
    p("widths_e200 is a 1-seed side row (200 epochs instead of 100) on the effect of more training.")
    p("Paper seeds: 5 in checks 1-2, 2 (seed0, seed1) in check 3, so check 3's spread rests on one pair.")
    p("")
    p("--- Verdicts (effect [95% CI], paper seed spread, per-fix-seed effect) ---")
    L.extend(summary_lines(v))

    c1 = v["check1"]
    p("")
    p("--- Check 1: single spike, spike tolerance (dB), seed-level ---")
    p("Units: cells = spike type x placement x target SNR (15, 20, 25 dB) of one sign; per-frame hits were")
    p(f"not saved, so the CI resamples cells plus each curve point from its saved paired-drop interval.")
    p(f"{c1['12']['unit']}")
    for tol in ("12", "3"):
        p(f"\n  ±{tol}: share of censored tolerances (no drop up to 60 dB): " +
          ", ".join(f"{g} {s:.2f}" for g, s in c1[tol]["censored_share"].items()))
        p(f"  {'cell':26s} {'paper':>6s} " + " ".join(f"{f:>12s}" for f in FIXES) + "   (group mean; verdict letter: + improves, - worsens, . none)")
        for j, cell in enumerate(c1[tol]["cells"]):
            row = f"  {cell:26s} {c1[tol]['group_means']['paper'][j]:6.1f} "
            for f in FIXES:
                r = c1[tol]["by_cell"][f][cell]
                mark = {"improves": "+", "worsens": "-"}.get(r["verdict"], ".")
                row += f" {c1[tol]['group_means'][f][j]:9.1f} {mark} "
            p(row)

    c2 = v["check2"]
    p("")
    p("--- Check 2: empty scene, weakest disturbance creating a detection ---")
    p(c2["unit"])
    p("Pooled rows: all shapes on the same 2000 frames, frames resampled jointly. Where most frames are")
    p("margin 0 for both sides (mode 'any' at ±12) or censored at 60 dB for both (some ±3 local shapes), the")
    p("median is a tie and the margin-0 share row carries the signal; read the per-shape rows too.")
    for key in c2["pooled"]:
        p(f"\n  {key}: per shape (effect dB [CI] spread verdict)")
        for f in FIXES:
            for s, r in c2["by_shape"][key][f].items():
                p(f"    {f:11s} {s:7s} {r['effect']:+6.1f} [{r['ci95'][0]:+6.1f}, {r['ci95'][1]:+6.1f}] "
                  f"spread {r['spread']:4.1f}  {r['verdict']}")
        p(f"  {key}: margin-0 share (frame already fires, or fires within ±tol of the shape, at the "
          f"lowest level), group mean over seeds")
        for g, by in c2["margin0_share"][key].items():
            p(f"    {g:11s} " + " ".join(f"{s} {np.mean(x):.3f}" for s, x in by.items()))

    c3 = v["check3"]
    p("")
    p("--- Check 3: white-box minimum-L2 margin, ±12 (new run on identical frames; seeds 8000/8100) ---")
    p(f"off: {c3['unit']['off']}; on: {c3['unit']['on']}")
    for kind in ("off", "on"):
        med = c3["medians"][kind]
        p(f"  {kind} medians on the {med['n']} samples attacked for every RF-LEGO model: " +
          ", ".join(f"{k.replace('RF-LEGO ', '')} {x:.1f}" for k, x in med.items() if k != "n"))
    p("  on, margin-0 share (fires on the clean empty frame): " +
      ", ".join(f"{k.replace('RF-LEGO ', '')} {x:.3f}" for k, x in c3["margin0_share"].items()))
    p("  Versus saved CFAR margins on the same samples (group mean - CFAR, median dB [CI], n):")
    for kind in ("off", "on"):
        for g, by in c3["vs_cfar"][kind].items():
            p(f"    {kind:3s} {g:11s} " + "  ".join(
                f"{c} {r['median']:+.1f} [{r['ci95'][0]:+.1f}, {r['ci95'][1]:+.1f}] n={r['n']}" for c, r in by.items()))
    p("  Reproduction of the saved check 3 run (same model, same samples, new PGD draws):")
    for kind, by in c3["reproduction"].items():
        for n, r in by.items():
            p(f"    {kind:3s} {n:22s} median new-saved {r['median_new_minus_saved']:+.2f} dB, "
              f"median |diff| {r['median_abs_diff']:.2f} dB (n={r['n']})")
    p("  Not found within the unlimited budget (censored at it), on the paired set:")
    for kind in ("off", "on"):
        for f in FIXES:
            nf = {k.replace("RF-LEGO ", ""): x for k, x in c3[kind][f]["not_found"].items() if x}
            if nf:
                p(f"    {kind} {f}: {nf}")
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- #
# Margin run wrapper: rflv-step4-margin plus per-frame clean/attacked flags
# --------------------------------------------------------------------------- #
def run_margin(argv: list[str]) -> None:
    """`rflv-step4-margin` unchanged, but the saved JSON also gets `per_frame` flags."""
    from rflvuls import step4_margin as M

    orig = M.build_summary

    def build_summary(dets, off, pool, res_off, res_on, clean_off, fired, checks, rs):
        summ = orig(dets, off, pool, res_off, res_on, clean_off, fired, checks, rs)

        def attacked(res, n):
            o = {}
            for k, r in res.items():
                a = np.zeros(n, dtype=bool)
                a[r["rows"]] = True
                o[k] = a.astype(int).tolist()
            return o

        summ["per_frame"] = {
            "off_detected_clean": {k: v.astype(int).tolist() for k, v in clean_off.items()},
            "on_fired_clean": {k: v.astype(int).tolist() for k, v in fired.items()},
            "off_attacked": attacked(res_off, len(off)),
            "on_attacked": attacked(res_on, len(pool)),
        }
        return summ

    M.build_summary = build_summary
    sys.argv = ["rflv-step4-fixes margin"] + argv
    M.main()


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "margin":
        run_margin(sys.argv[2:])
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="Run `rflv-step4-fixes margin [rflv-step4-margin options]` for the check 3 run.")
    ap.add_argument("--spike", type=Path, nargs=2, default=[INPUTS / "spike_tol12.json", INPUTS / "spike_tol3.json"],
                    help="check 1 results at ±12 and ±3")
    ap.add_argument("--empty", type=Path, default=INPUTS / "empty_thresholds.npz", help="check 2 per-frame thresholds")
    ap.add_argument("--margin-new", type=Path, default=OUT / "margin_fixes_tol12.json")
    ap.add_argument("--margin-saved", type=Path, default=Path("results/step4/margin/margin_tol12.json"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()

    rs = np.random.RandomState(BOOT_SEED)
    sp = {tol: json.loads(p.read_text()) for tol, p in zip(("12", "3"), args.spike)}
    for tol, d in sp.items():
        assert str(d["tol"]) == tol, (tol, d["tol"])
    groups2 = {"paper": [f"paper/seed{i}" for i in range(5)], "noise": ["noise/seed0", "noise/seed1"],
               "widths": ["widths/seed0", "widths/seed1"], "widths_e200": ["widths_e200/seed0"]}
    with np.load(args.empty) as z:
        npz = {k: z[k] for k in z.files}
    v = {
        "note": "Our trained RF-LEGO models stand in for the authors' model, which was not released.",
        "rule": "improves if the 95% bootstrap CI of the median paired (fix - paper) difference excludes 0 "
                "on the robust side and the effect exceeds the largest paper seed-pair median difference; "
                "worsens symmetrically; else no clear difference",
        "caveat": "widths and noise: 2 seeds each (weak verdicts); widths_e200: 1-seed side row; "
                  "check 3 has 2 paper seeds, checks 1-2 have 5",
        "boot_seed": BOOT_SEED, "n_boot": args.n_boot,
        "inputs": {"spike": [str(p) for p in args.spike], "empty": str(args.empty),
                   "margin_new": str(args.margin_new), "margin_saved": str(args.margin_saved)},
        "check1": {tol: check1(d, rs, args.n_boot) for tol, d in sp.items()},
        "check2": check2(npz, groups2, rs, args.n_boot),
    }
    v["check3"] = check3(json.loads(args.margin_new.read_text()), json.loads(args.margin_saved.read_text()),
                         rs, args.n_boot)
    v["summary"] = summary_lines(v)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "verdicts.json").write_text(json.dumps(v, indent=1))
    text = report(v)
    (args.out / "report.txt").write_text(text)
    print(text)
    print(f"Saved {args.out / 'verdicts.json'} and {args.out / 'report.txt'}")


if __name__ == "__main__":
    main()
