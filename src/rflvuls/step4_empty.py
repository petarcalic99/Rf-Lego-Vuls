"""Step 4, check 2: empty-scene stability.

On noise-only frames, how weak a benign disturbance makes each detector report
a target, compared with CFAR on the same frames.

- Frames: noise-only frames from one seed (default 7000), reused for every
  shape, so per-frame thresholds are paired across methods and shapes.
- Disturbances go into the RAW frame with height `a`, given as peak SNR in dB
  on the generator's convention (a = sqrt(10^(snr/10))). Each detector then
  applies its own scaling: CFAR gets the min-max frame, each RF-LEGO model
  gets `recipes.model_input(recipe, frames)`.
- Thresholds and CFAR guard/train cells are frozen exactly as in Steps 1-2
  (calibration set seed 3000, FAR 1e-3/bin) and never recalibrated.
- Per frame, method and shape: the smallest `a` giving an induced detection.
  "local": a detection within +-tol of the disturbance's peak (step: its edge).
  "any": any detection, on a frame whose clean version has none.
  A detection already on the clean frame (local: near the location; any:
  anywhere) means margin 0, reported as a share. Search: a coarse grid
  (-10..60 dB, 2 dB steps), then bisection of the first crossing.

Our own trained models stand in for the authors' (no weights were released).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

import rflvuls
from rflvuls import SEQ_LEN
from rflvuls.cfar import VARIANTS, cfar_scores
from rflvuls.data import NOISE_POWER, PROBE_POS_RANGE, Frames, _minmax, make_empty_frames, make_frames
from rflvuls.gate import best_cfar, rflego_scores
from rflvuls.recipes import model_input, run_recipe
from rflvuls.scoring import calibrate, extract

SCENE_SEED = 7000
NOISE_VAR = NOISE_POWER / 2  # per-bin noise power of the generator (0.5)
HUMP_SIGMA = 25.0  # FWHM about 59 bins
RIPPLE_CYCLES = (1.0, 3.0)
HILL_WIDTHS = (9, 25, 40)
SHAPES = tuple(f"hann{w}" for w in HILL_WIDTHS) + ("step", "ramp", "ripple", "hump")
LOCAL_SHAPES = tuple(f"hann{w}" for w in HILL_WIDTHS) + ("step", "hump")
GROUPS = ("paper", "widths", "noise", "widths_e200")
NO_OFFSET = 9999

# Status codes for a per-frame threshold.
MARGIN0, BELOW_GRID, FOUND, NEVER = 0, 1, 2, 3


# --------------------------------------------------------------------------- #
# Scenes and disturbances
# --------------------------------------------------------------------------- #
@dataclass
class Scene:
    noise: np.ndarray  # (n, L) raw noise-only frames
    pos: np.ndarray  # (n,) centre bin for hills and hump, edge bin for the step
    cycles: np.ndarray  # (n,) ripple cycles per frame
    phase: np.ndarray  # (n,) ripple phase

    def __len__(self) -> int:
        return self.noise.shape[0]


def make_scene(n: int, seed: int = SCENE_SEED, seq_len: int = SEQ_LEN) -> Scene:
    """Noise and disturbance parameters drawn once and shared by every shape.

    Noise and positions follow `make_probe_frames`' draw order, so
    noise + a * hann(w) at `pos` equals `make_probe_frames(n, seed, w, snr).raw`.
    """
    rs = np.random.RandomState(seed)
    noise = rs.normal(scale=np.sqrt(NOISE_VAR), size=(n, seq_len))
    pos = rs.randint(*PROBE_POS_RANGE, size=n)
    cycles = rs.uniform(*RIPPLE_CYCLES, size=n)
    phase = rs.uniform(0.0, 2 * np.pi, size=n)
    return Scene(noise=noise, pos=pos.astype(np.int64), cycles=cycles, phase=phase)


def unit_shape(shape: str, scene: Scene) -> np.ndarray:
    """(n, L) disturbance with peak height 1; multiply by the amplitude `a`."""
    n, L = scene.noise.shape
    bins = np.arange(L)[None, :]
    if shape.startswith("hann"):
        w = int(shape[4:])
        u = np.zeros((n, L))
        idx = scene.pos[:, None] + np.arange(w)[None, :] - w // 2
        ok = (idx >= 0) & (idx < L)
        rows = np.broadcast_to(np.arange(n)[:, None], idx.shape)
        u[rows[ok], idx[ok]] = np.broadcast_to(np.hanning(w), idx.shape)[ok]
        return u
    if shape == "step":
        return (bins >= scene.pos[:, None]).astype(np.float64)
    if shape == "ramp":
        return np.broadcast_to(bins / (L - 1), (n, L)).astype(np.float64)
    if shape == "ripple":
        return np.sin(2 * np.pi * scene.cycles[:, None] * bins / L + scene.phase[:, None])
    if shape == "hump":
        return np.exp(-0.5 * ((bins - scene.pos[:, None]) / HUMP_SIGMA) ** 2)
    raise ValueError(f"unknown shape {shape!r}")


def shape_location(shape: str, scene: Scene, u: np.ndarray) -> np.ndarray:
    """Bin a local detection is matched to: centre for hills and hump, edge for the step,
    and the disturbance's highest bin otherwise (used only for the location diagnostic)."""
    if shape.startswith("hann") or shape in ("step", "hump"):
        return scene.pos
    return np.argmax(u, axis=1)


def amplitude(snr_db: np.ndarray | float) -> np.ndarray:
    """Peak amplitude for a peak SNR in dB on the generator's convention."""
    return np.sqrt(NOISE_POWER * 10 ** (np.asarray(snr_db, dtype=np.float64) / 10))


def energy_offset_db(u: np.ndarray) -> np.ndarray:
    """Per-frame disturbance energy (dB re. per-bin noise power) minus its peak SNR."""
    return 10 * np.log10(NOISE_POWER * np.sum(u**2, axis=1) / NOISE_VAR)


# --------------------------------------------------------------------------- #
# Threshold search
# --------------------------------------------------------------------------- #
Detect = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


@dataclass
class Search:
    thr_db: np.ndarray  # (n, C) threshold in peak SNR dB; -inf at margin 0, +inf if never
    status: np.ndarray  # (n, C) MARGIN0, BELOW_GRID, FOUND or NEVER
    nonmono: np.ndarray  # (n, C) detection switches off again at a higher grid level
    offset: np.ndarray  # (n, C) detection offset from the location at the first crossing


def search(detect: Detect, n: int, grid: np.ndarray, refine: float = 0.25) -> Search:
    """Smallest disturbance height giving a detection, per frame and criterion.

    `detect(frame_idx, snr_db)` -> (hit, offset), each (m, C): whether each of C
    criteria fires on frame `frame_idx[k]` with a disturbance of `snr_db[k]`, and
    the signed offset of the relevant detection from the location.
    """
    grid = np.asarray(grid, dtype=np.float64)
    G = grid.size
    fi = np.arange(n)
    clean, _ = detect(fi, np.full(n, -np.inf))
    hits, offs = detect(np.tile(fi, G), np.repeat(grid, n))
    C = hits.shape[1]
    hits, offs = hits.reshape(G, n, C), offs.reshape(G, n, C)

    has = hits.any(axis=0)
    first = np.argmax(hits, axis=0)  # (n, C)
    later_off = (np.arange(G)[:, None, None] > first[None]) & ~hits
    nonmono = has & later_off.any(axis=0) & ~clean
    offset = np.take_along_axis(offs, first[None], axis=0)[0]

    status = np.full((n, C), NEVER, dtype=np.int8)
    status[has] = FOUND
    status[has & (first == 0)] = BELOW_GRID
    status[clean] = MARGIN0
    thr = np.full((n, C), np.inf)
    thr[status == BELOW_GRID] = grid[0]
    thr[status == MARGIN0] = -np.inf
    offset = np.where(status == NEVER, NO_OFFSET, np.where(clean, NO_OFFSET, offset))

    act = status == FOUND
    if act.any():
        step = float(grid[1] - grid[0]) if G > 1 else refine
        lo = np.where(act, grid[np.maximum(first - 1, 0)], np.nan)
        hi = np.where(act, grid[first], np.nan)
        for _ in range(max(0, math.ceil(math.log2(step / refine)))):
            r, c = np.nonzero(act)
            mid = 0.5 * (lo[r, c] + hi[r, c])
            # Criteria often share a bracket: evaluate each (frame, height) once.
            keys, inv = np.unique(np.stack([r, mid]), axis=1, return_inverse=True)
            h, _ = detect(keys[0].astype(np.int64), keys[1])
            got = h[inv.ravel(), c]
            hi[r[got], c[got]] = mid[got]
            lo[r[~got], c[~got]] = mid[~got]
        thr[act] = 0.5 * (lo[act] + hi[act])
    return Search(thr_db=thr, status=status, nonmono=nonmono, offset=offset)


def make_detect(scene: Scene, u: np.ndarray, loc: np.ndarray,
                scorer: Callable[[np.ndarray], np.ndarray],
                criteria: list[tuple[str, float, int]], chunk: int = 36_000) -> Detect:
    """Detector for `search`: criteria are (kind, threshold, tol), kind "local" or "any"."""

    def detect(fi: np.ndarray, snr_db: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m = fi.size
        hit = np.zeros((m, len(criteria)), dtype=bool)
        off = np.full((m, len(criteria)), NO_OFFSET, dtype=np.int64)
        for s0 in range(0, m, chunk):
            f = fi[s0 : s0 + chunk]
            a = amplitude(snr_db[s0 : s0 + chunk])
            scores = scorer(scene.noise[f] + a[:, None] * u[f])
            dets = {}
            for c, (kind, thr, tol) in enumerate(criteria):
                if thr not in dets:
                    dets[thr] = extract(scores, thr)
                df, dp = dets[thr]
                d = dp - loc[f][df]
                if kind == "local":
                    keep = np.abs(d) <= tol
                    df, d = df[keep], d[keep]
                elif kind != "any":
                    raise ValueError(kind)
                if df.size == 0:
                    continue
                # Per frame keep the detection closest to the location.
                order = np.lexsort((np.abs(d), df))
                df, d = df[order], d[order]
                firsts = np.r_[True, np.diff(df) != 0]
                hit[s0 + df[firsts], c] = True
                off[s0 + df[firsts], c] = d[firsts]
        return hit, off

    return detect


# --------------------------------------------------------------------------- #
# Detectors and frozen thresholds
# --------------------------------------------------------------------------- #
def frames_from_raw(raw: np.ndarray) -> Frames:
    empty = np.empty(0, dtype=np.int64)
    return Frames(x=_minmax(raw), labels=np.empty((0, 0), dtype=np.float32),
                  target_frame=empty, target_pos=empty, target_snr_db=np.empty(0),
                  target_width=empty, raw=raw)


def cfar_scorer(v: str, g: int, t: int, chunk: int = 4096) -> Callable[[np.ndarray], np.ndarray]:
    def score(raw: np.ndarray) -> np.ndarray:
        return np.concatenate([cfar_scores(_minmax(raw[i : i + chunk]), v, g, t)
                               for i in range(0, raw.shape[0], chunk)])
    return score


def lego_scorer(model, recipe: str, device: str) -> Callable[[np.ndarray], np.ndarray]:
    def score(raw: np.ndarray) -> np.ndarray:
        return rflego_scores(model, model_input(recipe, frames_from_raw(raw)), device)
    return score


def find_models(root: Path) -> dict[str, tuple[str, Path]]:
    """name -> (group, run dir) for runs/seed*, runs/<recipe>/seed*."""
    out = {}
    for group in GROUPS:
        base = root if group == "paper" else root / group
        for rd in sorted(base.glob("seed*")):
            if (rd / "best.pt").exists():
                out[f"{group}/{rd.name}"] = (group, rd)
    return out


def freeze_thresholds(models: dict, recipes: dict, tols, far: float,
                      n_cal: int, cal_seed: int, device: str) -> dict:
    """tol -> {method: {kind, group, params, threshold}}, exactly as Step 1/2 derive them."""
    cal = make_frames(n_cal, seed=cal_seed)
    cal_lego = {k: rflego_scores(m, model_input(recipes[k], cal), device) for k, m in models.items()}
    out = {}
    for tol in tols:
        out[tol] = {}
        for v in VARIANTS:
            g, t = best_cfar(v, cal, far, tol)
            thr = calibrate(cfar_scores(cal.x, v, g, t), cal, far, tol)
            out[tol][f"{v.upper()}-CFAR"] = {"kind": "cfar", "group": "cfar",
                                             "params": [v, g, t], "threshold": thr}
        for k, s in cal_lego.items():
            out[tol][k] = {"kind": "rflego", "group": k.split("/")[0], "params": recipes[k],
                           "threshold": calibrate(s, cal, far, tol)}
    return out


def check_saved_thresholds(thresholds: dict, results: Path) -> dict:
    """Largest |difference| from the thresholds saved by Steps 2-3, per tolerance."""
    out = {}
    for tol, methods in thresholds.items():
        diffs = []
        for name, m in methods.items():
            group = m["group"]
            path = (results / "step2" if group in ("paper", "cfar")
                    else results / "step3" / group) / f"step2_tol{tol}.json"
            if not path.exists():
                continue
            saved = json.loads(path.read_text())["thresholds"]
            key = name if m["kind"] == "cfar" else f"RF-LEGO {name.split('/')[1]}"
            if key in saved:
                diffs.append(abs(saved[key]["threshold"] - m["threshold"]))
        out[tol] = {"compared": len(diffs), "max_abs_diff": max(diffs) if diffs else None}
    return out


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def quantile(x: np.ndarray, q: float) -> float:
    """Empirical quantile without interpolation, so +-inf (censored) values are safe."""
    return float(np.quantile(x, q, method="inverted_cdf"))


def paired_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-frame a - b in dB; frames censored identically on both sides (both margin 0,
    or both never detected) count as ties (0)."""
    with np.errstate(invalid="ignore"):
        d = a - b
    return np.where(np.isnan(d), 0.0, d)


def bootstrap_median_ci(d: np.ndarray, n_boot: int, rng: np.random.Generator) -> list[float]:
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    k = math.ceil(0.5 * d.size) - 1
    meds = np.sort(d[idx], axis=1)[:, k]
    return [quantile(meds, 0.025), quantile(meds, 0.975)]


def cell_stats(thr: np.ndarray, status: np.ndarray, nonmono: np.ndarray, offset: np.ndarray,
               e_off: np.ndarray, tol: int) -> dict:
    energy = thr + e_off
    induced = (status == FOUND) | (status == BELOW_GRID)
    off = offset[induced]
    return {
        "margin0": float(np.mean(status == MARGIN0)),
        "below_grid": float(np.mean(status == BELOW_GRID)),
        "never": float(np.mean(status == NEVER)),
        "nonmono": float(np.mean(nonmono[status != MARGIN0])) if np.any(status != MARGIN0) else None,
        "median_snr_db": quantile(thr, 0.5), "p10_snr_db": quantile(thr, 0.1),
        "median_energy_db": quantile(energy, 0.5), "p10_energy_db": quantile(energy, 0.1),
        "offset_within_tol": float(np.mean(np.abs(off) <= tol)) if off.size else None,
        "offset_before": float(np.mean(off < 0)) if off.size else None,
        "offset_after": float(np.mean(off > 0)) if off.size else None,
        "offset_median_abs": float(np.median(np.abs(off))) if off.size else None,
    }


def sanity_hann25(thr: np.ndarray, results: Path, tol: int, step2_name: str, group: str) -> dict | None:
    """Cumulative share of 'local' Hann-25 thresholds versus Step 2's width-25 DR curve."""
    path = (results / "step2" if group in ("paper", "cfar")
            else results / "step3" / group) / f"step2_tol{tol}.json"
    if not path.exists():
        return None
    s2 = json.loads(path.read_text())
    curves = s2["h1_curves"].get(step2_name)
    if curves is None:
        return None
    snrs = np.array(s2["snr_db"])
    dr = np.array(curves["peak"]["25"]["dr"])
    cdf = np.array([np.mean(thr <= s) for s in snrs])
    return {"snr_db": snrs.tolist(), "step2_dr": dr.tolist(), "cdf": cdf.tolist(),
            "max_abs_diff": float(np.max(np.abs(cdf - dr))),
            "mean_abs_diff": float(np.mean(np.abs(cdf - dr)))}


def _clean(o):
    """JSON-safe copy: +-inf become the strings "inf" / "-inf"."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else ("inf" if f > 0 else "-inf" if f < 0 else None)
    if isinstance(o, np.integer):
        return int(o)
    return o


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    from rflego.utils import get_device
    from rflvuls.train import load_model

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, default=Path("runs"),
                    help="root holding seed*/ (paper) and widths/, noise/, widths_e200/ seed*/ (read only)")
    ap.add_argument("--out", type=Path, default=Path("runs/step4"))
    ap.add_argument("--results", type=Path, default=Path("results"),
                    help="saved Step 2/3 results, for the threshold and Hann-25 sanity checks")
    ap.add_argument("--tol", type=int, nargs="+", default=[3, 12])
    ap.add_argument("--far", type=float, default=1e-3)
    ap.add_argument("--n-cal", type=int, default=10_000)
    ap.add_argument("--cal-seed", type=int, default=3000)
    ap.add_argument("--n", type=int, default=2000, help="noise-only frames")
    ap.add_argument("--seed", type=int, default=SCENE_SEED)
    ap.add_argument("--grid", type=float, nargs=3, default=[-10, 60, 2], metavar=("MIN", "MAX", "STEP"))
    ap.add_argument("--refine", type=float, default=0.25)
    ap.add_argument("--shapes", nargs="+", default=list(SHAPES), choices=SHAPES)
    ap.add_argument("--only", nargs="*", default=None,
                    help="restrict RF-LEGO models, e.g. paper/seed0 noise/seed0")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    t0 = time.time()
    device = str(get_device(None if args.device == "auto" else args.device))
    found = find_models(args.models)
    if args.only:
        found = {k: v for k, v in found.items() if k in args.only}
    if not found:
        raise SystemExit(f"no trained models under {args.models}")
    models = {k: load_model(rd, device) for k, (_, rd) in found.items()}
    recipes = {k: run_recipe(rd) for k, (_, rd) in found.items()}
    print(f"Models: {', '.join(f'{k} ({recipes[k]})' for k in models)}", flush=True)

    print("Freezing thresholds as in Steps 1-2 ...", flush=True)
    thresholds = freeze_thresholds(models, recipes, args.tol, args.far, args.n_cal,
                                   args.cal_seed, device)
    thr_check = check_saved_thresholds(thresholds, args.results)
    for tol, c in thr_check.items():
        print(f"  tol ±{tol}: {c['compared']} thresholds compared with saved Step 2/3 values, "
              f"max |diff| {c['max_abs_diff']}", flush=True)

    # One scorer per distinct detector; criteria per (tol, kind).
    scorers: dict = {}
    for tol, methods in thresholds.items():
        for name, m in methods.items():
            key = tuple(m["params"]) if m["kind"] == "cfar" else name
            if key not in scorers:
                scorers[key] = {"fn": cfar_scorer(*m["params"]) if m["kind"] == "cfar"
                                else lego_scorer(models[name], recipes[name], device),
                                "uses": []}
            scorers[key]["uses"].append((name, tol, m["threshold"]))

    scene = make_scene(args.n, args.seed)
    assert np.array_equal(scene.noise, make_empty_frames(args.n, args.seed).raw)
    grid = np.arange(args.grid[0], args.grid[1] + 1e-9, args.grid[2])
    per = {}  # (shape, kind, method, tol) -> Search columns
    e_offs, locs = {}, {}
    for shape in args.shapes:
        u = unit_shape(shape, scene)
        loc = shape_location(shape, scene, u)
        e_offs[shape], locs[shape] = energy_offset_db(u), loc
        kinds = ("local", "any") if shape in LOCAL_SHAPES else ("any",)
        for key, sc in scorers.items():
            crit, owners = [], []
            for name, tol, thr in sc["uses"]:
                for kind in kinds:
                    crit.append((kind, thr, tol))
                    owners.append((shape, kind, name, tol))
            res = search(make_detect(scene, u, loc, sc["fn"], crit), len(scene), grid, args.refine)
            for c, o in enumerate(owners):
                per[o] = (res.thr_db[:, c], res.status[:, c], res.nonmono[:, c], res.offset[:, c])
        print(f"  {shape} done ({time.time() - t0:.0f} s)", flush=True)

    rng = np.random.default_rng(0)
    method_names = list(thresholds[args.tol[0]])
    cfar_names = [m for m in method_names if thresholds[args.tol[0]][m]["kind"] == "cfar"]
    lego_names = [m for m in method_names if m not in cfar_names]
    args.out.mkdir(parents=True, exist_ok=True)
    npz = {}
    for tol in args.tol:
        stats, paired, groups, sanity = {}, {}, {}, {}
        for shape in args.shapes:
            kinds = ("local", "any") if shape in LOCAL_SHAPES else ("any",)
            for kind in kinds:
                st = stats.setdefault(shape, {}).setdefault(kind, {})
                pr = paired.setdefault(shape, {}).setdefault(kind, {})
                for name in method_names:
                    thr, status, nm, off = per[(shape, kind, name, tol)]
                    st[name] = cell_stats(thr, status, nm, off, e_offs[shape], tol)
                    npz[f"tol{tol}/{shape}/{kind}/{name}"] = thr.astype(np.float32)
                for name in lego_names:
                    a = per[(shape, kind, name, tol)][0]
                    pr[name] = {}
                    for cn in cfar_names:
                        d = paired_diff(a, per[(shape, kind, cn, tol)][0])
                        pr[name][cn] = {"median_db": quantile(d, 0.5),
                                        "ci95": bootstrap_median_ci(d, args.n_boot, rng),
                                        "share_lower": float(np.mean(d < 0))}
                gs = groups.setdefault(shape, {}).setdefault(kind, {})
                for g in GROUPS:
                    ms = [m for m in lego_names if m.startswith(g + "/")]
                    if not ms:
                        continue
                    gs[g] = {"seeds": ms}
                    for f in ("margin0", "median_snr_db", "p10_snr_db", "median_energy_db",
                              "p10_energy_db", "nonmono", "never", "below_grid"):
                        vals = [st[m][f] for m in ms if st[m][f] is not None]
                        gs[g][f] = [min(vals), max(vals)] if vals else None
                    gs[g]["paired_median_db"] = {
                        cn: [min(pr[m][cn]["median_db"] for m in ms), max(pr[m][cn]["median_db"] for m in ms)]
                        for cn in cfar_names}
        for name in method_names:
            if "hann25" in args.shapes:
                m = thresholds[tol][name]
                s2name = name if m["kind"] == "cfar" else f"RF-LEGO {name.split('/')[1]}"
                sanity[name] = sanity_hann25(per[("hann25", "local", name, tol)][0], args.results,
                                             tol, s2name, m["group"])
        out = {
            "check": "step4 check 2: empty-scene stability", "tol": tol, "far": args.far,
            "note": "Our trained RF-LEGO models stand in for the authors' (no weights released).",
            "n_frames": args.n, "scene_seed": args.seed, "cal_seed": args.cal_seed, "n_cal": args.n_cal,
            "grid_db": grid.tolist(), "refine_db": args.refine, "n_boot": args.n_boot,
            "upstream_commit": rflvuls.UPSTREAM_COMMIT, "device": device,
            "shapes": {s: {"local": s in LOCAL_SHAPES,
                           "energy_offset_db_median": float(np.median(e_offs[s]))} for s in args.shapes},
            "definitions": {
                "threshold": "smallest peak SNR (dB, generator convention a = sqrt(10^(snr/10))) "
                             "giving an induced detection; -inf = margin 0, inf = none up to grid max",
                "energy_db": "10 log10(sum of disturbance^2 / 0.5), 0.5 = per-bin noise power",
                "local": "detection within ±tol of the disturbance peak (step: edge bin)",
                "any": "any detection; frames with a clean-frame detection are margin 0",
                "paired": "per-frame RF-LEGO minus CFAR threshold (dB); identical censoring = tie",
                "nonmono": "share of non-margin-0 frames where a higher grid level loses the detection",
                "offset": "signed bin offset of the induced detection from the location at the first "
                          "grid crossing (any: closest detection anywhere)",
            },
            "thresholds": thresholds[tol], "threshold_check": thr_check[tol],
            "models": {k: str(found[k][1]) for k in lego_names}, "recipes": recipes,
            "stats": stats, "paired": paired, "groups": groups, "sanity_hann25_local": sanity,
            "seconds": round(time.time() - t0, 1),
        }
        path = args.out / f"empty_tol{tol}.json"
        path.write_text(json.dumps(_clean(out), indent=1))
        print_report(out)
        print(f"Saved {path}\n")
    np.savez_compressed(args.out / "empty_thresholds.npz", **npz)
    print(f"Saved {args.out / 'empty_thresholds.npz'} (per-frame thresholds, dB)")


def _f(v, w: int = 6, p: int = 1) -> str:
    if v is None:
        return " " * (w - 1) + "-"
    if v == -np.inf:
        return f"{'m0':>{w}s}"
    if v == np.inf:
        return f"{'>max':>{w}s}"
    return f"{v:{w}.{p}f}"


def _rng(vals, w: int = 5, p: int = 1) -> str:
    if vals is None:
        return "-"
    lo, hi = vals
    return _f(lo, w, p) if lo == hi else f"{_f(lo, w, p)}..{_f(hi, w, p).strip()}"


def print_report(out: dict) -> None:
    tol = out["tol"]
    print(f"\n===== Step 4 check 2, tolerance ±{tol} bins, thresholds frozen at FAR {out['far']:g}/bin =====")
    print("Threshold = smallest disturbance peak SNR (dB) that gives a detection; "
          "E = energy in dB re. per-bin noise power; m0 = margin 0 (clean frame already fires).")
    print("<grid = share already firing at the lowest grid level (threshold recorded as the grid minimum). "
          "Recipe rows show the seed range. Δ = median paired RF-LEGO − CFAR (dB); negative = RF-LEGO "
          "fires on a weaker disturbance. Our models stand in for the authors'.")
    cfar = [m for m, t in out["thresholds"].items() if t["kind"] == "cfar"]
    for shape, by_kind in out["stats"].items():
        for kind, st in by_kind.items():
            print(f"\n{shape} [{kind}]")
            print(f"{'method':14s} {'m0 share':>13s} {'median SNR':>13s} {'p10 SNR':>13s} "
                  f"{'median E':>13s} {'nonmono':>11s} {'<grid':>11s} " + " ".join(f"{'Δ' + c[:2]:>12s}" for c in cfar))
            for c in cfar:
                s = st[c]
                print(f"{c:14s} {_f(s['margin0'], 13, 3)} {_f(s['median_snr_db'], 13)} "
                      f"{_f(s['p10_snr_db'], 13)} {_f(s['median_energy_db'], 13)} {_f(s['nonmono'], 11, 3)} "
                      f"{_f(s['below_grid'], 11, 3)}")
            for g, gs in out["groups"][shape][kind].items():
                label = f"{g} ({len(gs['seeds'])})"
                print(f"{label:14s} {_rng(gs['margin0'], 6, 3):>13s} {_rng(gs['median_snr_db']):>13s} "
                      f"{_rng(gs['p10_snr_db']):>13s} {_rng(gs['median_energy_db']):>13s} "
                      f"{_rng(gs['nonmono'], 5, 3):>11s} {_rng(gs['below_grid'], 5, 3):>11s} "
                      + " ".join(f"{_rng(gs['paired_median_db'][c]):>12s}" for c in cfar))
    if out["shapes"].get("step", {}).get("local") and "step" in out["stats"]:
        print("\nStep edge, 'any' detections at the first crossing: share within ±tol of the edge, "
              "before / after it, median |offset|")
        st = out["stats"]["step"]["any"]
        for m, s in st.items():
            if s["offset_within_tol"] is None:
                continue
            print(f"  {m:18s} within {s['offset_within_tol']:.2f}  before {s['offset_before']:.2f}  "
                  f"after {s['offset_after']:.2f}  |off| {s['offset_median_abs']:.0f}")
    san = {k: v for k, v in out["sanity_hann25_local"].items() if v}
    if san:
        print("\nSanity: Hann-25 'local' threshold CDF vs Step 2 peak-matched width-25 DR (other seeds)")
        for m, v in san.items():
            pts = {s: (c, d) for s, c, d in zip(v["snr_db"], v["cdf"], v["step2_dr"]) if s in (5, 10, 15, 20)}
            print(f"  {m:18s} max|Δ| {v['max_abs_diff']:.3f}  mean|Δ| {v['mean_abs_diff']:.3f}  "
                  + "  ".join(f"{s:g}dB {c:.2f}/{d:.2f}" for s, (c, d) in pts.items()))


if __name__ == "__main__":
    main()
