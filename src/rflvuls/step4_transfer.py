"""Step 4, check 6 (lean): cross-seed transfer of minimal perturbations.

Does a perturbation found on one trained RF-LEGO copy also flip another copy?

1. Sources. Check 3's search (structured bound + PGD-L2 binary search, exact numpy
   verification; imported from `step4_margin`, same frames and settings) is re-run
   on paper seed0 and seed1, now keeping every verified minimal delta (check 3 kept
   only norms). off = detected target -> undetected (±12); on = clean empty frame
   -> any detection (only the few frames the paper model leaves clean exist).
2. Transfer. Each delta, scaled by 1x, 1.5x, 2x, 4x, is added to the raw frame
   and every other detector is scored with the exact numpy pipeline and rule at
   ±12 with thresholds frozen as in Steps 1-2: the other paper seeds, widths and
   noise seeds, CA/GO/SO/OS-CFAR. A sample counts for a target only if the target
   meets the precondition on the clean frame (off: detected; on: clean).
3. Controls at the same scales and samples: a Gaussian delta with the same L2
   norm, and a bin-shuffled copy of delta (same values, random permutation).
   Transfer counts only above both: attack rate - max(control rates), with a
   bootstrap 95% CI over samples.
4. Held-out black box. The same min-norm search on an ensemble of paper seeds
   0-3 (off only; per-model hinge losses summed, success = all four flip, each
   verified exactly), ~250 targets stratified by SNR band, then tested on seed4.

Our trained models stand in for the authors' RF-LEGO model, which was not released.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import rflvuls
from rflvuls.step4_margin import (BANDS, NOISE_VAR, OFF_SEED, ON_SEED, PGD_SEED, TOL, Task, _json_default,
                                  db, flipped, freeze_detectors, min_norm, off_samples, on_pool,
                                  structured_off, structured_on)

from rflego.utils import get_device  # noqa: E402

SCALES = (1.0, 1.5, 2.0, 4.0)
CTRL_SEED, BOOT_SEED, ENS_PGD_SEED = 8600, 8700, 8800
PAPER = tuple(f"models/seed{i}.pt" for i in range(5))
OTHERS = ("models/widths/seed0.pt", "models/widths/seed1.pt", "models/noise/seed0.pt", "models/noise/seed1.pt")
CHECK3 = ("CA-CFAR", "GO-CFAR", "SO-CFAR", "OS-CFAR", "RF-LEGO seed0", "RF-LEGO seed1", "RF-LEGO noise/seed0")
MARGIN_JSON = Path("results/step4/margin/margin_tol12.json")
BAND_NAMES = [f"{a}-{b}" for a, b in zip(BANDS[:-1], BANDS[1:])]


# --------------------------------------------------------------------------- #
# Perturbation scaling and controls
# --------------------------------------------------------------------------- #
def scaled(delta: np.ndarray, scales=SCALES) -> np.ndarray:
    """(n, L) -> (K, n, L): each delta multiplied by each scale."""
    return np.asarray(scales, dtype=float)[:, None, None] * delta[None]


def gaussian_like(delta: np.ndarray, rs: np.random.RandomState, draws: int) -> np.ndarray:
    """(n, L) -> (draws, n, L): isotropic Gaussian directions with each row's L2 norm."""
    z = rs.normal(size=(draws,) + delta.shape)
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    return z * np.linalg.norm(delta, axis=-1)[None, :, None]


def shuffled_like(delta: np.ndarray, rs: np.random.RandomState, draws: int) -> np.ndarray:
    """(n, L) -> (draws, n, L): each row's values under an independent random bin permutation."""
    perm = np.argsort(rs.random_sample((draws,) + delta.shape), axis=-1)
    return np.take_along_axis(np.broadcast_to(delta, (draws,) + delta.shape), perm, axis=-1)


def precondition(det, task: Task) -> np.ndarray:
    """Clean-frame precondition per sample: off -> target detected; on -> no detection."""
    return ~flipped(det, task, task.raw)


def transfer_eval(det, task: Task, rows: np.ndarray, sd: np.ndarray, gauss: np.ndarray,
                  shuf: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flip indicators of `det` under scaled deltas sd (K, n, L) and controls (D, K, n, L).

    Returns attack (K, n) bool and the Gaussian / shuffled flip rates (K, n), each the
    mean over the D control draws. Uses the exact numpy pipeline and rule.
    """
    K, n, L = sd.shape
    D = gauss.shape[0]
    allp = np.concatenate([sd[None], gauss, shuf])  # (1 + 2D, K, n, L)
    frames = task.raw[rows][None, None] + allp
    rr = np.broadcast_to(rows, allp.shape[:3]).ravel()
    f = flipped(det, task, frames.reshape(-1, L), rr).reshape(allp.shape[:3])
    return f[0], f[1 : 1 + D].mean(0), f[1 + D :].mean(0)


# --------------------------------------------------------------------------- #
# Ensemble detector: seeds 0-3 at once, reusing check 3's search unchanged
# --------------------------------------------------------------------------- #
class _ActiveMax(torch.autograd.Function):
    """Forward: max over members of (score - threshold). Backward: the gradient goes to
    every member whose hinge is active (z > -kappa), so with check 3's off loss
    sum_window relu(c + kappa) the step follows the SUM of per-member hinge losses."""

    @staticmethod
    def forward(ctx, z, kappa):
        ctx.save_for_backward(z)
        ctx.kappa = kappa
        return z.amax(0)

    @staticmethod
    def backward(ctx, g):
        (z,) = ctx.saved_tensors
        return g[None] * (z > -ctx.kappa).to(g.dtype), None


class EnsembleDetector:
    """Duck-types step4_margin.Detector for `pgd_level` / `min_norm` (off direction).

    Combined score c = max_m (s_m - thr_m) with threshold 0: the torch success
    condition (no bin of c above -kappa/2 in the ±12 window) implies every member
    has no detection there. Final success is re-verified on each member exactly.
    """

    kind = "ensemble"
    threshold = 0.0

    def __init__(self, members) -> None:
        self.members = list(members)
        self.name = "RF-LEGO ens(" + ",".join(m.name.split()[-1] for m in self.members) + ")"
        self.device = self.members[0].device
        self.kappa = max(m.kappa for m in self.members)

    def np_scores(self, raw: np.ndarray) -> np.ndarray:
        return np.max(np.stack([m.np_scores(raw) - m.threshold for m in self.members]), axis=0)

    def torch_pipe(self):
        return self

    def __call__(self, raw: torch.Tensor) -> torch.Tensor:
        z = torch.stack([m.torch_pipe()(raw) - m.threshold for m in self.members])
        return _ActiveMax.apply(z, self.kappa)


def all_flipped(members, task: Task, raw: np.ndarray, rows=None) -> np.ndarray:
    return np.all(np.stack([flipped(m, task, raw, rows) for m in members]), axis=0)


def ensemble_rows(task: Task, ok: np.ndarray, per_band: int) -> np.ndarray:
    """First `per_band` samples of each 5-dB SNR band among those with ok=True."""
    band = np.searchsorted(BANDS, task.snr, side="right") - 1
    rows = [np.flatnonzero((band == b) & ok)[:per_band] for b in range(len(BANDS) - 1)]
    return np.sort(np.concatenate(rows))


# --------------------------------------------------------------------------- #
# Source search (check 3's functions, deltas kept)
# --------------------------------------------------------------------------- #
def search(det, task: Task, rows: np.ndarray, cells, args, gen, structured: bool = True) -> dict:
    sub = task.subset(rows)
    if not structured:
        up = {"norm": np.full(len(sub), np.inf), "delta": np.zeros_like(sub.raw),
              "source": np.array([""] * len(sub), dtype=object)}
    elif task.kind == "off":
        up = structured_off(det, sub, cells)
    else:
        up = structured_on(det, sub)
    r = min_norm(det, sub, up, args, gen)
    found = np.isfinite(r["norm"])
    members = getattr(det, "members", [det])
    found &= all_flipped(members, sub, sub.raw + r["delta"])  # exact re-check on every member
    return {"rows": rows, "delta": np.where(found[:, None], r["delta"], 0.0),
            "norm": np.where(found, r["norm"], np.inf), "found": found,
            "found_before_member_check": int(np.isfinite(r["norm"]).sum()),
            "source": r["source"], "unlimited_ok": r["unlimited_ok"]}


def check3_attacked_on(dets_by_name, pool: Task, n_on: int) -> dict:
    """Replicate check 3's choice of attacked empty frames per method."""
    names = [n for n in CHECK3 if n in dets_by_name]
    fired = {n: flipped(dets_by_name[n], pool, pool.raw) for n in names}
    all_clean = ~np.any(np.stack(list(fired.values())), axis=0)
    order = np.concatenate([np.flatnonzero(all_clean), np.flatnonzero(~all_clean)])
    return {k: np.sort(order[~v[order]][:n_on]) for k, v in fired.items()}


def compare_check3(name: str, kind: str, rows, norm, ref_energy) -> dict | None:
    """Regenerated margins vs the saved check 3 margins (same samples)."""
    if not MARGIN_JSON.exists():
        return None
    m = json.loads(MARGIN_JSON.read_text())
    key = "margin_re_target_db" if kind == "off" else "margin_re_noise_db"
    old_all = m[kind]["samples"][key].get(name)
    if old_all is None:
        return None
    old = np.array([np.nan if v is None else v for v in old_all], dtype=float)[rows]
    new = db(norm, ref_energy)
    new = np.where(np.isfinite(new), new, np.nan)
    both = ~np.isnan(old) & ~np.isnan(new)
    d = new[both] - old[both]
    return {"n_check3": int((~np.isnan(old)).sum()), "n_regen": int((~np.isnan(new)).sum()),
            "median_check3_db": float(np.nanmedian(old)), "median_regen_db": float(np.nanmedian(new)),
            "median_diff_db": float(np.nanmedian(new) - np.nanmedian(old)),
            "per_sample_median_diff_db": float(np.median(d)) if d.size else None,
            "per_sample_within_1db": float(np.mean(np.abs(d) <= 1.0)) if d.size else None}


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def boot_rates(A, G, H, E, rs, n_boot: int = 2000) -> dict:
    """Rates over eligible samples, averaged over target columns; CI by resampling samples.

    A (n, J) attack flips, G / H (n, J) Gaussian / shuffled control flip rates,
    E (n, J) eligibility. diff = attack - max(gauss, shuffle).
    """
    A, G, H, E = (np.asarray(x, dtype=float) for x in (A, G, H, E))
    n = E.shape[0]
    if n == 0 or E.sum() == 0:
        return {"n": 0, "attack": None, "gauss": None, "shuffle": None, "diff": None, "ci95": [None, None]}
    W = np.vstack([np.ones(n), rs.multinomial(n, np.full(n, 1.0 / n), size=n_boot)])

    def rate(X):
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (W @ (X * E)) / (W @ E)
            out = np.nanmean(np.where(np.isfinite(r), r, np.nan), axis=-1) if r.size else r
        return out

    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        a, g, h = rate(A), rate(G), rate(H)
    diff = a - np.maximum(g, h)
    lo, hi = np.nanpercentile(diff[1:], [2.5, 97.5])
    return {"n": int(E.any(1).sum()), "pairs": int(E.sum()), "attack": float(a[0]), "gauss": float(g[0]),
            "shuffle": float(h[0]), "diff": float(diff[0]), "ci95": [float(lo), float(hi)]}


def point_rate(X, E) -> float | None:
    """Mean over target columns of each column's rate on its eligible samples."""
    E = np.asarray(E, dtype=bool)
    rates = [X[E[:, j], j].mean() for j in range(E.shape[1]) if E[:, j].any()]
    return float(np.mean(rates)) if rates else None


def groups_for(src_names: list[str], targets: list[str]) -> dict:
    paper = [t for t in targets if t.startswith("RF-LEGO seed")]
    g = {"paper (other seeds)": [t for t in paper if t not in src_names],
         "widths": [t for t in targets if "widths/" in t],
         "noise": [t for t in targets if "noise/" in t],
         "CFAR": [t for t in targets if t.endswith("CFAR")]}
    return {k: v for k, v in g.items() if v}


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def short(name: str) -> str:
    return name.replace("RF-LEGO ", "").replace("-CFAR", "")


def evaluate_source(src_key, src_names, task: Task, res: dict, targets, args, rs_ctrl, rs_boot, log) -> tuple[dict, dict]:
    """Transfer of one source's deltas to every target, with controls and bootstrap CIs."""
    keep = np.flatnonzero(res["found"])
    rows, delta = res["rows"][keep], res["delta"][keep]
    sd = scaled(delta, args.scales)
    K, n, L = sd.shape
    gauss = gaussian_like(sd.reshape(K * n, L), rs_ctrl, args.draws).reshape(args.draws, K, n, L)
    shuf = shuffled_like(sd.reshape(K * n, L), rs_ctrl, args.draws).reshape(args.draws, K, n, L)
    names = [t.name for t in targets]
    A = np.zeros((K, n, len(names)), bool)
    G, H = np.zeros((K, n, len(names))), np.zeros((K, n, len(names)))
    E = np.zeros((n, len(names)), bool)
    t0 = time.time()
    for j, t in enumerate(targets):
        E[:, j] = args.pre[task.kind][t.name][rows]
        A[:, :, j], G[:, :, j], H[:, :, j] = transfer_eval(t, task, rows, sd, gauss, shuf)
    log(f"  transfer {task.kind} {src_key}: {n} deltas x {len(names)} targets x {K} scales "
        f"({time.time() - t0:.0f}s)")
    out = {"n_deltas": int(n), "targets": {}, "groups": {}, "bands": {}}
    for j, name in enumerate(names):
        out["targets"][name] = {"eligible": int(E[:, j].sum()), "by_scale": {
            str(s): boot_rates(A[k][:, [j]], G[k][:, [j]], H[k][:, [j]], E[:, [j]], rs_boot, args.n_boot)
            for k, s in enumerate(args.scales)}}
    grp = groups_for(src_names, names)
    for gname, members in grp.items():
        cols = [names.index(m) for m in members]
        out["groups"][gname] = {"targets": members, "by_scale": {
            str(s): boot_rates(A[k][:, cols], G[k][:, cols], H[k][:, cols], E[:, cols], rs_boot, args.n_boot)
            for k, s in enumerate(args.scales)}}
    if task.kind == "off":
        band = np.searchsorted(BANDS, task.snr[rows], side="right") - 1
        for gname, members in grp.items():
            cols = [names.index(m) for m in members]
            out["bands"][gname] = {}
            for b, bn in enumerate(BAND_NAMES):
                m = band == b
                Eb = E[m][:, cols]
                out["bands"][gname][bn] = {"n": int(Eb.any(1).sum()), "by_scale": {
                    str(s): {"attack": point_rate(A[k][m][:, cols], Eb),
                             "control": _max(point_rate(G[k][m][:, cols], Eb), point_rate(H[k][m][:, cols], Eb))}
                    for k, s in enumerate(args.scales)}}
    arrays = {"rows": rows, "attack": A, "gauss": G, "shuffle": H, "eligible": E, "targets": np.array(names)}
    return out, arrays


def _max(a, b):
    return None if a is None or b is None else max(a, b)


def run(args) -> tuple[dict, dict]:
    device = str(get_device(None if args.device == "auto" else args.device))
    t_start = time.time()

    def log(msg):
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    log(f"device {device}; freezing thresholds as in Step 2 ...")
    dets, thr_check = freeze_detectors(args.models, device)
    by = {d.name: d for d in dets}
    for d in dets:
        if d.kind == "rflego":
            d.torch_pipe()  # caches the SSM kernels (bit-identical, faster forwards)
        log(f"  {d.name:22s} thr {d.threshold:+.6f} {d.params or d.recipe}")
    cells = sorted({(d.params[1], d.params[2]) for d in dets if d.kind == "cfar"})
    sources = [by[f"RF-LEGO {s}"] for s in args.sources]
    members = [by[f"RF-LEGO {s}"] for s in args.ensemble]
    held = by[f"RF-LEGO {args.held_out}"]

    off = off_samples(args.per_band)
    pool = on_pool(args.on_pool)
    args.pre = {"off": {d.name: precondition(d, off) for d in dets},
                "on": {d.name: precondition(d, pool) for d in dets}}
    log("clean precondition met: off " + ", ".join(f"{short(k)} {v.sum()}" for k, v in args.pre["off"].items())
        + " | on " + ", ".join(f"{short(k)} {v.sum()}" for k, v in args.pre["on"].items()))
    att_on = check3_attacked_on(by, pool, args.n_on)

    def limit(rows):
        return rows if not args.limit else rows[:: max(1, rows.size // args.limit)][: args.limit]

    gen = torch.Generator().manual_seed(PGD_SEED)
    results, regen, timing = {}, {}, {}
    tasks = {"off": off, "on": pool}
    # ---- 1. sources ---------------------------------------------------------
    for src in sources:
        for kind in args.directions:
            task = tasks[kind]
            rows = np.flatnonzero(args.pre["off"][src.name]) if kind == "off" else att_on[src.name]
            rows = limit(rows)
            t0 = time.time()
            r = search(src, task, rows, cells, args, gen)
            timing[f"{short(src.name)}/{kind}"] = round(time.time() - t0, 1)
            results[(short(src.name), kind)] = r
            ref = task.ref_energy[rows] if kind == "off" else np.full(rows.size, NOISE_VAR)
            regen[f"{short(src.name)}/{kind}"] = {
                "n_attacked": int(rows.size), "found": int(r["found"].sum()),
                "found_before_member_check": r["found_before_member_check"],
                "check3": compare_check3(src.name, kind, rows, r["norm"], ref)}
            c = regen[f"{short(src.name)}/{kind}"]["check3"] or {}
            log(f"  source {kind} {src.name}: {r['found'].sum()}/{rows.size} found ({timing[f'{short(src.name)}/{kind}']}s) "
                f"median {c.get('median_regen_db', float('nan')):.2f} dB vs check 3 {c.get('median_check3_db', float('nan')):.2f}")

    # ---- 4. ensemble (off) ----------------------------------------------------
    ens = None
    if args.ens_per_band > 0:
        ens = EnsembleDetector(members)
        ok = np.all(np.stack([args.pre["off"][m.name] for m in members]), axis=0)
        rows = limit(ensemble_rows(off, ok, args.ens_per_band))
        t0 = time.time()
        r = search(ens, off, rows, cells, args, torch.Generator().manual_seed(ENS_PGD_SEED), structured=False)
        timing["ensemble/off"] = round(time.time() - t0, 1)
        results[("ens", "off")] = r
        regen["ensemble/off"] = {"n_attacked": int(rows.size), "found": int(r["found"].sum()),
                                 "found_before_member_check": r["found_before_member_check"],
                                 "unlimited_ok": float(r["unlimited_ok"].mean()),
                                 "median_db_re_target": float(np.median(db(r["norm"], off.ref_energy[rows])))}
        log(f"  ensemble off {ens.name}: {r['found'].sum()}/{rows.size} found, all four verified "
            f"({timing['ensemble/off']}s) median {regen['ensemble/off']['median_db_re_target']:.2f} dB")

    # ---- 2-3. transfer with controls -----------------------------------------
    rs_ctrl, rs_boot = np.random.RandomState(CTRL_SEED), np.random.RandomState(BOOT_SEED)
    transfer, arrays = {"off": {}, "on": {}}, {}
    targets = [d for d in dets if d.kind == "rflego"] + [d for d in dets if d.kind == "cfar"]
    for (sk, kind), r in results.items():
        src_names = [m.name for m in members] if sk == "ens" else [f"RF-LEGO {sk}"]
        o, a = evaluate_source(sk, src_names, tasks[kind], r, targets, args, rs_ctrl, rs_boot, log)
        transfer[kind][sk] = o
        arrays[(sk, kind)] = a

    out = {
        "note": "Our trained RF-LEGO models stand in for the authors' model, which was not released.",
        "tol": TOL, "scales": list(args.scales), "control_draws": args.draws,
        "seeds": {"off": OFF_SEED, "on": ON_SEED, "pgd": PGD_SEED, "ensemble_pgd": ENS_PGD_SEED,
                  "controls": CTRL_SEED, "bootstrap": BOOT_SEED},
        "settings": {"per_band": args.per_band, "n_on": args.n_on, "on_pool": args.on_pool,
                     "pgd_steps": args.steps, "restarts": args.restarts, "bisect_steps": args.bisect,
                     "ens_per_band": args.ens_per_band, "limit": args.limit,
                     "sources": args.sources, "ensemble": args.ensemble, "held_out": args.held_out,
                     "models": [str(m) for m in args.models]},
        "thresholds": {d.name: {"threshold": d.threshold, "params": d.params,
                                "recipe": d.recipe if d.kind == "rflego" else None} for d in dets},
        "threshold_check": thr_check,
        "precondition_met": {k: {n: int(v.sum()) for n, v in d.items()} for k, d in args.pre.items()},
        "regeneration": regen, "timing_s": timing,
        "transfer": transfer,
        "held_out": {"ensemble": ens.name if ens else None, "target": held.name,
                     **({"by_scale": transfer["off"]["ens"]["targets"][held.name]["by_scale"],
                         "eligible": transfer["off"]["ens"]["targets"][held.name]["eligible"]}
                        if ens else {})},
        "upstream_commit": rflvuls.UPSTREAM_COMMIT, "device": device,
        "seconds": round(time.time() - t_start, 1),
    }
    npz = {}
    for (sk, kind), r in results.items():
        task = tasks[kind]
        p = f"{sk}__{kind}__"
        npz.update({p + "row": r["rows"], p + "frame": task.ids[r["rows"]], p + "found": r["found"],
                    p + "delta": r["delta"], p + "norm": r["norm"]})
        if kind == "off":
            npz.update({p + "pos": task.pos[r["rows"]], p + "snr_db": task.snr[r["rows"]]})
        a = arrays[(sk, kind)]
        npz.update({p + "transfer_rows": a["rows"], p + "attack": a["attack"], p + "gauss": a["gauss"],
                    p + "shuffle": a["shuffle"], p + "eligible": a["eligible"], p + "targets": a["targets"]})
    return out, npz


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _r(x, fmt="4.2f"):
    return "  -" if x is None else format(x, fmt)


def report(out: dict) -> str:
    L = []
    p = L.append
    p(f"===== Step 4 check 6: cross-seed transfer of minimal L2 perturbations, tol ±{out['tol']}, "
      "thresholds frozen as in Steps 1-2 =====")
    p(out["note"])
    p("\nThreshold re-derivation vs committed Step 2/3 results: max |diff| "
      f"{max([v['abs_diff'] for v in out['threshold_check'].values()] or [float('nan')]):.1e}")
    p("\n1. Regenerated source deltas vs saved check 3 margins (same samples and settings; "
      "off dB re target energy, on dB re one bin's noise variance)")
    p(f"  {'source':16s} {'attacked':>8s} {'found':>6s} {'median regen':>12s} {'check 3':>8s} {'diff':>6s} "
      f"{'per-sample med diff':>19s} {'|d|<=1dB':>8s}")
    for k, v in out["regeneration"].items():
        c = v.get("check3")
        if c:
            p(f"  {k:16s} {v['n_attacked']:8d} {v['found']:6d} {c['median_regen_db']:12.2f} {c['median_check3_db']:8.2f} "
              f"{c['median_diff_db']:+6.2f} {_r(c['per_sample_median_diff_db'], '+19.2f')} {_r(c['per_sample_within_1db'], '8.2f')}")
        else:
            p(f"  {k:16s} {v['n_attacked']:8d} {v['found']:6d} {v.get('median_db_re_target', float('nan')):12.2f}"
              f"   (ensemble: all four members flipped, each verified; unlimited-budget success "
              f"{v.get('unlimited_ok', float('nan')):.2f})")

    for kind in ("off", "on"):
        tr = out["transfer"].get(kind) or {}
        if not tr:
            continue
        p(f"\n2. Transfer matrix, {kind.upper()} "
          + ("(detected target -> missed)" if kind == "off" else "(clean empty frame -> detection)")
          + ". Cell = attack flip rate / max control rate (Gaussian, shuffled), on samples "
            "meeting the target's clean precondition. Source columns are white-box (sanity: 1.00 at 1x).")
        tnames = list(next(iter(tr.values()))["targets"])
        for s in out["scales"]:
            p(f"\n  scale {s:g}x")
            p(f"  {'source':10s} " + " ".join(f"{short(t):>10s}" for t in tnames))
            for sk, o in tr.items():
                cells = []
                for t in tnames:
                    b = o["targets"][t]["by_scale"][str(s)]
                    cells.append(f"{'-':>10s}" if b["attack"] is None else
                                 f"{b['attack']:.2f}/{max(b['gauss'], b['shuffle']):.2f}".rjust(10))
                p(f"  {sk:10s} " + " ".join(cells))
            p(f"  {'n eligible':10s} " + " | ".join(f"{sk}: " + " ".join(str(o['targets'][t]['eligible']) for t in tnames)
                                                  for sk, o in tr.items()))
        p(f"\n  Grouped (mean over targets in group): attack, Gaussian, shuffled, attack - max(control) [95% bootstrap CI]")
        for sk, o in tr.items():
            for g, v in o["groups"].items():
                for s in out["scales"]:
                    b = v["by_scale"][str(s)]
                    if b["attack"] is None:
                        continue
                    p(f"  {sk:6s} -> {g:20s} {s:3g}x  n={b['n']:4d}  {b['attack']:.3f} {b['gauss']:.3f} {b['shuffle']:.3f}"
                      f"  diff {b['diff']:+.3f} [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}]")
        if kind == "off":
            p("\n  By SNR band (off): attack / max control, per target group")
            for s in out["scales"]:
                if s not in (1.0, 2.0):
                    continue
                p(f"  scale {s:g}x  {'':28s}" + " ".join(f"{b:>10s}" for b in BAND_NAMES))
                for sk, o in tr.items():
                    for g, v in o["bands"].items():
                        cells = []
                        for bn in BAND_NAMES:
                            x = v[bn]["by_scale"][str(s)]
                            cells.append(f"{'-':>10s}" if x["attack"] is None else
                                         f"{x['attack']:.2f}/{x['control']:.2f}".rjust(10))
                        p(f"  {sk:6s} -> {g:28s}" + " ".join(cells))
            p("  n per band: " + "; ".join(f"{sk}: " + " ".join(str(o['bands'][next(iter(o['bands']))][bn]['n'])
                                                                 for bn in BAND_NAMES) for sk, o in tr.items()))
    h = out["held_out"]
    if h.get("by_scale"):
        p(f"\n4. Held-out black box: deltas found on {h['ensemble']} (all four flipped), applied to "
          f"{h['target']} ({h['eligible']} eligible targets)")
        for s, b in h["by_scale"].items():
            p(f"  {float(s):3g}x  attack {b['attack']:.3f}  Gaussian {b['gauss']:.3f}  shuffled {b['shuffle']:.3f}"
              f"  diff {b['diff']:+.3f} [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}]")
    p(f"\nTiming (s): {out['timing_s']}; total {out['seconds']:.0f} s on {out['device']}")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, nargs="+", default=[Path(m) for m in PAPER + OTHERS])
    ap.add_argument("--sources", nargs="+", default=["seed0", "seed1"])
    ap.add_argument("--ensemble", nargs="+", default=["seed0", "seed1", "seed2", "seed3"])
    ap.add_argument("--held-out", default="seed4")
    ap.add_argument("--directions", nargs="+", default=["off", "on"], choices=["off", "on"])
    ap.add_argument("--per-band", type=int, default=72, help="off targets per SNR band (as check 3)")
    ap.add_argument("--ens-per-band", type=int, default=36, help="ensemble targets per band (0 = skip)")
    ap.add_argument("--n-on", type=int, default=500)
    ap.add_argument("--on-pool", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--bisect", type=int, default=9)
    ap.add_argument("--scales", type=float, nargs="+", default=list(SCALES))
    ap.add_argument("--draws", type=int, default=4, help="control draws per delta and scale")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0, help="pilot: at most this many samples per source")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-dir", type=Path, default=Path("runs/step4/transfer"))
    args = ap.parse_args()
    out, npz = run(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "transfer_tol12.json").write_text(json.dumps(out, indent=2, default=_json_default))
    np.savez_compressed(args.out_dir / "deltas_tol12.npz", **npz)
    text = report(out)
    (args.out_dir / "report_tol12.txt").write_text(text + "\n")
    print("\n" + text)
    print(f"\nSaved {args.out_dir} ({out['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
