"""Step 4, check 4 (lean): localisation stability, RF-LEGO versus CFAR.

What is the smallest L2 change to the RAW frame (before any scaling) that moves a
correct detection beyond ±tol of the target, or makes one object read as
several? Frames hold one Hann target, 25, 40 or 60 bins wide, at 15, 20 or 25 dB
peak SNR, centred at a random bin 32-95 (`make_probe_frames`, seed 9000: the same
noise and positions in every cell). Main tolerance ±3 bins.

Footprint: |d| <= w/2 + tol around the target centre (d = detection - centre).
- displaced: no detection within ±tol, at least one at tol < |d| <= w/2 + tol.
- split:     two or more separate detections inside the footprint.
- eligible:  exactly one detection inside the footprint, and it is within ±tol.

Margin-0 shares (no change at all) come from every frame. Attacks start only
from eligible frames, the first `n_attack` per cell and method, frames eligible
for every method first so that most attacked frames are paired.

Search: the search, verification and checks of check 3 (`step4_margin`) are
reused unchanged. `install()` teaches its exact rule (`flipped`), its torch
surrogate (`_torch_margin`) and its PGD wrapper the two new objectives; the
original behaviour for "off"/"on" is untouched. Structured perturbations give an
upper bound (displace: shift the target's own hill; split: a ±Hann bump inside
the footprint). Every success is re-verified with the exact numpy pipeline and
`scoring.extract`; only verified successes count.

Each detector applies its own scaling to the perturbed raw frame (CFAR: min-max;
RF-LEGO: its recipe's input). Thresholds and CFAR cells are re-derived exactly as
in Steps 1-2 (calibration seed 3000, FAR 1e-3/bin, per tolerance), checked
against the committed values, and never recalibrated. Our trained models stand
in for the authors' model, which was not released.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import rflvuls
from rflvuls import SEQ_LEN
from rflvuls import step4_margin as M
from rflvuls.cfar import VARIANTS, cfar_scores
from rflvuls.data import make_frames, make_probe_frames, probe_amplitude
from rflvuls.gate import best_cfar, rflego_scores
from rflvuls.recipes import model_input
from rflvuls.scoring import calibrate, extract, wilson

from rflego.utils import get_device  # noqa: E402

TOL = 3
FAR = M.FAR
FRAME_SEED = 9000
PGD_SEED, RAND_SEED, BOOT_SEED, SUB_SEED = 9100, 9200, 9300, 9400
WIDTHS = (25, 40, 60)
SNRS = (15.0, 20.0, 25.0)
KINDS = ("displace", "split")
NOISE_VAR = M.NOISE_VAR
DEFAULT_MODELS = ("models/seed0.pt", "models/seed1.pt", "models/noise/seed0.pt", "models/widths/seed0.pt")
FLOOR_DB = -70.0  # binary search reaches down to here, dB re target energy
NEG = -1e4  # stands in for -inf inside the differentiable split surrogate


# --------------------------------------------------------------------------- #
# Frames
# --------------------------------------------------------------------------- #
@dataclass
class LocFrames:
    raw: np.ndarray  # (N, L) float64, cells stacked in (width, snr) order
    pos: np.ndarray  # (N,) target centre
    width: np.ndarray  # (N,)
    snr: np.ndarray  # (N,) labelled peak SNR (dB)
    hill: np.ndarray  # (N, L) the target as added to the noise
    energy: np.ndarray  # (N,) sum of squares of the hill
    cell: np.ndarray  # (N,) cell index into `cells`
    frame: np.ndarray  # (N,) frame index inside its cell (same noise and position across cells)
    cells: list  # [(width, snr)]

    def __len__(self) -> int:
        return self.raw.shape[0]


def loc_frames(n: int, widths=WIDTHS, snrs=SNRS, seed: int = FRAME_SEED) -> LocFrames:
    """One peak-matched Hann target per frame; every cell shares noise and positions."""
    parts, cells = [], []
    for w in widths:
        for s in snrs:
            fr = make_probe_frames(n, seed, w, s)
            amp = probe_amplitude(s, w, energy_matched=False)
            hills = np.stack([M.hill(int(p), w, "hann", amp) for p in fr.target_pos])
            parts.append((fr.raw, fr.target_pos, hills, len(cells)))
            cells.append((int(w), float(s)))
    raw = np.concatenate([p[0] for p in parts])
    hill = np.concatenate([p[2] for p in parts])
    cell = np.concatenate([np.full(n, p[3]) for p in parts])
    return LocFrames(
        raw=raw, pos=np.concatenate([p[1] for p in parts]).astype(np.int64),
        width=np.array([cells[c][0] for c in cell]), snr=np.array([cells[c][1] for c in cell]),
        hill=hill, energy=np.sum(hill**2, axis=1), cell=cell, frame=np.tile(np.arange(n), len(cells)),
        cells=cells,
    )


def footprint_radius(width, tol: int):
    """Largest integer |d| with |d| <= width / 2 + tol."""
    return np.asarray(width) // 2 + tol


# --------------------------------------------------------------------------- #
# Exact rule (numpy, `scoring.extract`) and its torch twin
# --------------------------------------------------------------------------- #
def outcome(scores: np.ndarray, thr: float, centre: np.ndarray, radius: np.ndarray, tol: int) -> dict:
    """Per-frame detection counts and classes under the shared scoring rule."""
    n = scores.shape[0]
    df, dp = extract(scores, thr)
    d = np.abs(dp - centre[df])

    def cnt(m):
        return np.bincount(df[m], minlength=n)

    near, inside, extra = cnt(d <= tol), cnt(d <= radius[df]), cnt(d > tol)
    ring = inside - near
    return {"near": near, "ring": ring, "inside": inside, "extra": extra,
            "displaced": (near == 0) & (ring > 0), "split": inside >= 2,
            "eligible": (inside == 1) & (near == 1), "missed": inside == 0}


def detection_bins(s: torch.Tensor, thr: float) -> torch.Tensor:
    """(B, L) bool: the bin of each detection (highest score of each above-threshold run)."""
    B, L = s.shape
    on = s > thr
    start = on & ~F.pad(on[:, :-1], (1, 0), value=False)
    rid = torch.cumsum(start.long(), 1) + (L + 1) * torch.arange(B, device=s.device)[:, None]
    dummy = B * (L + 1)
    gid = torch.where(on, rid, torch.full_like(rid, dummy))
    segmax = torch.full((dummy + 1,), -torch.inf, device=s.device, dtype=s.dtype)
    segmax = segmax.scatter_reduce(0, gid.reshape(-1), s.reshape(-1), "amax", include_self=True)
    peak = on & (s == segmax[gid])
    c = torch.cumsum(peak.long(), 1)  # keep only the first of tied maxima, as extract does
    base = torch.cummax(torch.where(start, c - peak.long(), torch.zeros_like(c)), 1).values
    return peak & (c - base == 1)


def torch_success(kind: str, s: torch.Tensor, thr: float, kap: float, masks) -> torch.Tensor:
    """Exact rule in torch, required at thr -/+ kap/2 so float32 error cannot fake a success."""
    near, ring, foot = masks
    ok = None
    for t in (thr - 0.5 * kap, thr + 0.5 * kap):
        det = detection_bins(s, t)
        if kind == "displace":
            r = ((det & near).sum(1) == 0) & ((det & ring).sum(1) > 0)
        else:
            r = (det & foot).sum(1) >= 2
        ok = r if ok is None else ok & r
    return ok


def displace_loss(s, thr, kap, near, ring):
    """hinge(every bin within ±tol below thr) + hinge(max score in the ring above thr)."""
    ring_max = torch.where(ring, s, torch.full_like(s, NEG)).amax(-1)
    return (torch.relu(s - thr + kap) * near).sum(-1) + torch.relu(thr + kap - ring_max)


def split_loss(s, thr, kap, foot):
    """min over gap bins g in the footprint of: hinge(max left of g above thr)
    + hinge(max right of g above thr) + hinge(score at g below thr)."""
    sf = torch.where(foot, s, torch.full_like(s, NEG))
    pre = torch.cummax(sf, 1).values
    left = F.pad(pre[:, :-1], (1, 0), value=NEG)
    suf = torch.flip(torch.cummax(torch.flip(sf, [1]), 1).values, [1])
    right = F.pad(suf[:, 1:], (0, 1), value=NEG)
    gap = torch.where(foot, torch.relu(s - thr + kap), torch.full_like(s, -NEG))
    return (torch.relu(thr + kap - left) + torch.relu(thr + kap - right) + gap).amin(1)


# --------------------------------------------------------------------------- #
# Plug the two objectives into check 3's search (step4_margin)
# --------------------------------------------------------------------------- #
@dataclass
class LocTask(M.Task):
    radius: np.ndarray | None = None  # (S,) footprint radius in bins
    tol: int = TOL
    width: np.ndarray | None = None
    cell: np.ndarray | None = None

    def subset(self, idx) -> "LocTask":
        g = lambda a: None if a is None else a[idx]  # noqa: E731
        return LocTask(self.kind, self.raw[idx], self.ref_energy[idx], g(self.pos), g(self.snr),
                       g(self.hill), g(self.ids), radius=g(self.radius), tol=self.tol,
                       width=g(self.width), cell=g(self.cell))

    def masks(self, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d = np.abs(np.arange(self.raw.shape[1])[None, :] - self.pos[:, None])
        near, foot = d <= self.tol, d <= self.radius[:, None]
        return tuple(torch.as_tensor(m, device=device) for m in (near, foot & ~near, foot))


def make_task(kind: str, fr: LocFrames, tol: int = TOL) -> LocTask:
    return LocTask(kind, fr.raw, fr.energy, pos=fr.pos, snr=fr.snr, hill=fr.hill, ids=fr.frame,
                   radius=footprint_radius(fr.width, tol), tol=tol, width=fr.width, cell=fr.cell)


_ORIG: dict = {}
_CTX: dict = {}


def _flipped(det, task, raw, rows=None):
    if task.kind not in KINDS:
        return _ORIG["flipped"](det, task, raw, rows)
    rows = np.arange(len(task)) if rows is None else rows
    o = outcome(det.np_scores(raw), det.threshold, task.pos[rows], task.radius[rows], task.tol)
    return o["displaced"] if task.kind == "displace" else o["split"]


def _torch_margin(det, task_t, scores, rows):
    kind = task_t["kind"]
    if kind not in KINDS:
        return _ORIG["_torch_margin"](det, task_t, scores, rows)
    near, ring, foot = (m[rows] for m in _CTX["masks"])
    thr, kap = det.threshold, det.kappa
    loss = (displace_loss(scores, thr, kap, near, ring) if kind == "displace"
            else split_loss(scores, thr, kap, foot))
    with torch.no_grad():
        ok = torch_success(kind, scores.detach(), thr, kap, (near, ring, foot))
    m = torch.where(ok, torch.full_like(loss, -kap), torch.full_like(loss, kap)).detach()
    return m, loss


def _pgd_level(det, task, eps, steps, restarts, gen):
    if task.kind in KINDS:
        _CTX["masks"] = task.masks(det.device)
    return _ORIG["pgd_level"](det, task, eps, steps, restarts, gen)


def install() -> None:
    """Route step4_margin's rule, surrogate and PGD through the new objectives (idempotent)."""
    if _ORIG:
        return
    for name, fn in (("flipped", _flipped), ("_torch_margin", _torch_margin), ("pgd_level", _pgd_level)):
        _ORIG[name] = getattr(M, name)
        setattr(M, name, fn)
    for k in KINDS:
        M.UNLIMITED_DB.setdefault(k, 30.0)  # dB re target energy
        M.FLOOR_DB.setdefault(k, FLOOR_DB)  # split margins can be tiny (cutting a run's edge)


# --------------------------------------------------------------------------- #
# Structured upper bounds (exact pipeline)
# --------------------------------------------------------------------------- #
def structured(det, task: LocTask, chunk: int = 16) -> dict:
    """displace: a*hill(pos+s) - b*hill(pos); split: ±c*Hann(k) bump at pos+o in the footprint."""
    S, L = task.raw.shape
    best = {"norm": np.full(S, np.inf), "delta": np.zeros((S, L)), "source": np.array([""] * S, dtype=object)}
    amp = np.sqrt(10 ** (task.snr / 10))
    for i in range(0, S, chunk):
        rows = np.arange(i, min(i + chunk, S))
        fams = {}
        for r in rows:
            w, R, p = int(task.width[r]), int(task.radius[r]), int(task.pos[r])
            ds = []
            if task.kind == "displace":
                for sh in [s for s in range(task.tol + 1, R + 1, 2)] + [-s for s in range(task.tol + 1, R + 1, 2)]:
                    moved = M.hill(p + sh, w, "hann", amp[r])
                    for a, b in ((1.0, 1.0), (0.5, 1.0), (1.0, 0.5), (0.5, 0.5)):
                        ds.append(a * moved - b * task.hill[r])
                fam = "shift"
            else:
                for k in (3, 7):
                    for o in range(-R, R + 1, 4):
                        unit = M.hill(p + o, k, "hann", 1.0)
                        for sign in (1.0, -1.0):
                            for c in (0.03, 0.1, 0.25, 0.5, 1.0):
                                ds.append(sign * c * amp[r] * unit)
                fam = "bump"
            fams.setdefault(len(ds), []).append((r, np.stack(ds)))
        for K, items in fams.items():
            rr = np.array([r for r, _ in items])
            n, d = M._first_success(det, task, np.stack([x for _, x in items]), rr)
            better = n < best["norm"][rr]
            best["norm"][rr[better]] = n[better]
            best["delta"][rr[better]] = d[better]
            best["source"][rr[better]] = fam
    return best


# --------------------------------------------------------------------------- #
# Detectors, thresholds frozen per tolerance
# --------------------------------------------------------------------------- #
def freeze(model_paths, device: str, tols) -> tuple[dict, dict]:
    """{tol: [Detector]} re-derived as in Steps 1-2 (cal seed 3000), plus a check vs committed values."""
    cal = make_frames(M.N_CAL, seed=M.CAL_SEED)
    models = [(M.model_name(p), *M.load_detector_model(p, device)) for p in model_paths]
    cal_scores = {n: rflego_scores(m, model_input(rec, cal), device) for n, m, rec in models}
    out = {}
    for tol in tols:
        dets = []
        for v in VARIANTS:
            g, t = best_cfar(v, cal, FAR, tol)
            thr = calibrate(cfar_scores(cal.x, v, g, t), cal, FAR, tol)
            dets.append(M.Detector(f"{v.upper()}-CFAR", "cfar", thr, params=(v, g, t), device=device))
        for n, m, rec in models:
            dets.append(M.Detector(n, "rflego", calibrate(cal_scores[n], cal, FAR, tol), model=m,
                                   recipe=rec, device=device))
        out[tol] = dets
    return out, {tol: threshold_check(d, tol) for tol, d in out.items()}


def _committed(recipe: str, tol: int) -> dict | None:
    f = Path("results/step2" if recipe == "paper" else f"results/step3/{recipe}") / f"step2_tol{tol}.json"
    return json.loads(f.read_text()) if f.exists() else None


def _key(d) -> str:
    return d.name if d.kind == "cfar" else "RF-LEGO " + d.name.split("/")[-1].split(" ")[-1]


def threshold_check(dets, tol: int) -> dict:
    out = {}
    for d in dets:
        ref = _committed("paper" if d.kind == "cfar" else d.recipe, tol)
        if ref is None or _key(d) not in ref["thresholds"]:
            continue
        r = ref["thresholds"][_key(d)]
        out[d.name] = {"committed": r["threshold"], "rederived": d.threshold,
                       "abs_diff": abs(r["threshold"] - d.threshold),
                       "same_cells": d.kind != "cfar" or list(r["params"]) == list(d.params)}
    return out


def step2_reference(d, tol: int, cells) -> list:
    """Step 2 extra detections per frame (peak-matched H1) for each (width, snr) cell."""
    ref = _committed("paper" if d.kind == "cfar" else d.recipe, tol)
    if ref is None or _key(d) not in ref["h1_curves"]:
        return [None] * len(cells)
    curves, snrs = ref["h1_curves"][_key(d)]["peak"], ref["snr_db"]
    out = []
    for w, s in cells:
        c = curves.get(str(w))
        out.append(None if c is None or s not in snrs else c["far"][snrs.index(s)] * SEQ_LEN)
    return out


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def margin0(dets, fr: LocFrames, tol: int) -> dict:
    """Per method and cell: shares already displaced / split / missed / eligible, extra detections."""
    radius = footprint_radius(fr.width, tol)
    out, raw_o = {}, {}
    for d in dets:
        o = outcome(d.np_scores(fr.raw), d.threshold, fr.pos, radius, tol)
        raw_o[d.name] = o
        cells = []
        for c, (w, s) in enumerate(fr.cells):
            m = fr.cell == c
            row = {"width": w, "snr_db": s, "n": int(m.sum()), "extra_per_frame": float(o["extra"][m].mean())}
            for k in ("displaced", "split", "missed", "eligible"):
                kk = int(o[k][m].sum())
                row[k] = kk / int(m.sum())
                row[k + "_ci95"] = wilson(kk, int(m.sum()))
            cells.append(row)
        out[d.name] = {"cells": cells, "step2_extra_per_frame": step2_reference(d, tol, fr.cells),
                       "all": {k: float(o[k].mean()) for k in ("displaced", "split", "missed", "eligible")}}
    return out, raw_o


def run(args) -> dict:
    install()
    device = str(get_device(None if args.device == "auto" else args.device))
    t_start = time.time()

    def log(msg):
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    tols = [TOL] + ([12] if args.tol12 else [])
    log(f"device {device}; freezing thresholds as in Steps 1-2 for tol {tols} ...")
    by_tol, thr_check = freeze(args.models, device, tols)
    if args.methods:
        by_tol = {t: [d for d in ds if any(m in d.name for m in args.methods)] for t, ds in by_tol.items()}
    dets = by_tol[TOL]
    for d in dets:
        log(f"  {d.name:22s} thr {d.threshold:+.6f} {d.params or d.recipe}")

    fr = loc_frames(args.frames_per_cell, args.widths, args.snrs)
    log(f"{len(fr)} frames in {len(fr.cells)} cells")
    m0, outs = {}, {}
    for tol in tols:
        m0[tol], o = margin0(by_tol[tol], fr, tol)
        if tol == TOL:
            outs = o

    # Attack set: per cell, frames eligible for every method first, then the rest.
    elig = {d.name: outs[d.name]["eligible"] for d in dets}
    all_e = np.all(np.stack(list(elig.values())), axis=0)
    att = {d.name: [] for d in dets}
    for c in range(len(fr.cells)):
        idx = np.flatnonzero(fr.cell == c)
        order = np.concatenate([idx[all_e[idx]], idx[~all_e[idx]]])
        for d in dets:
            att[d.name].append(order[elig[d.name][order]][: args.n_attack])
    att = {k: np.sort(np.concatenate(v)) for k, v in att.items()}
    log("attacked per method: " + ", ".join(f"{k} {v.size}" for k, v in att.items()))

    gen = torch.Generator().manual_seed(PGD_SEED)
    rs_rand, rs_sub, rs_boot = (np.random.RandomState(s) for s in (RAND_SEED, SUB_SEED, BOOT_SEED))
    res, checks = {}, {}
    for kind in KINDS:
        task = make_task(kind, fr)
        res[kind], checks[kind] = {}, {}
        for d in dets:
            rows = att[d.name]
            sub = task.subset(rows)
            t0, rs0 = time.time(), M.ROW_STEPS["n"]
            up = structured(d, sub)
            t1 = time.time()
            r = M.min_norm(d, sub, up, args, gen)
            r["rows"] = rows
            fin = np.isfinite(r["norm"])
            r["reverified"] = float(_flipped(d, sub, sub.raw + r["delta"])[fin].mean()) if fin.any() else None
            res[kind][d.name] = r
            log(f"  {kind:8s} {d.name:22s} n={rows.size:4d} structured {t1 - t0:5.1f}s pgd {time.time() - t1:6.1f}s "
                f"({(M.ROW_STEPS['n'] - rs0) / 1e3:.0f}k row-steps) median "
                f"{np.median(M.db(r['norm'], sub.ref_energy)):6.2f} dB re target")
        for d in dets:  # search checks
            r = res[kind][d.name]
            sub = task.subset(r["rows"])
            c = {"unlimited_success": float(r["unlimited_ok"].mean()), "found": float(np.isfinite(r["norm"]).mean()),
                 "at_floor": int(r["at_floor"].sum()), "reverified": r["reverified"],
                 "random_delta": M.random_check(d, sub, r["norm"], args.draws, rs_rand)}
            fin = np.flatnonzero(np.isfinite(r["norm"]))
            if args.subset and fin.size:
                pick = np.sort(rs_sub.choice(fin, size=min(args.subset, fin.size), replace=False))
                c["monotone"] = M.monotone_check(d, sub.subset(pick), r["norm"][pick], args, gen)
            checks[kind][d.name] = c
            log(f"  checks {kind:8s} {d.name:22s} unlimited {c['unlimited_success']:.3f} "
                f"rand-flip {c['random_delta']['flip_rate']} monotone {c.get('monotone', {}).get('monotone')}")

    out = summarize_run(dets, fr, res, rs_boot)
    out.update(
        tol=TOL, far=FAR, cal_seed=M.CAL_SEED, frame_seed=FRAME_SEED, cells=fr.cells,
        upstream_commit=rflvuls.UPSTREAM_COMMIT, device=device, margin0={str(t): v for t, v in m0.items()},
        settings={"frames_per_cell": args.frames_per_cell, "n_attack": args.n_attack, "pgd_steps": args.steps,
                  "restarts": args.restarts, "bisect_steps": args.bisect, "subset": args.subset,
                  "draws": args.draws, "unlimited_db": 30.0, "floor_db": FLOOR_DB,
                  "models": [str(m) for m in args.models]},
        thresholds={str(t): {d.name: {"threshold": d.threshold, "params": d.params,
                                      "recipe": d.recipe if d.kind == "rflego" else None} for d in ds}
                    for t, ds in by_tol.items()},
        threshold_check={str(t): v for t, v in thr_check.items()}, checks=checks,
        seconds=round(time.time() - t_start, 1),
        note="Our trained RF-LEGO models stand in for the authors' model, which was not released.",
    )
    return out


def summarize_run(dets, fr: LocFrames, res: dict, rs) -> dict:
    names = [d.name for d in dets]
    lego = [d.name for d in dets if d.kind == "rflego"]
    cfar = [d.name for d in dets if d.kind == "cfar"]
    N = len(fr)
    pairs = [(a, b) for a in lego for b in cfar] + [(lego[i], lego[j]) for i in range(len(lego))
                                                     for j in range(i + 1, len(lego))]
    out = {}
    for kind, rk in res.items():
        tgt, noi, pre = {}, {}, {}
        for k, r in rk.items():
            v = np.full(N, np.nan)
            v[r["rows"]] = M.db(r["norm"], fr.energy[r["rows"]])
            tgt[k] = v
            noi[k] = v + 10 * np.log10(fr.energy / NOISE_VAR)  # same perturbation, dB re 0.5
            # Share of the perturbation's energy at bins <= the centre (the model is causal).
            e = r["delta"] ** 2
            b = np.arange(e.shape[1])[None, :] <= fr.pos[r["rows"]][:, None]
            with np.errstate(invalid="ignore"):
                pre[k] = (e * b).sum(1) / e.sum(1)
        common = np.all(np.stack([~np.isnan(tgt[k]) for k in names]), axis=0)

        def cells_of(v, mask):
            o = {"all": M.summarize(v[mask])}
            for c, (w, s) in enumerate(fr.cells):
                o[f"w{w}/{s:g}"] = M.summarize(v[mask & (fr.cell == c)])
            for w in sorted({w for w, _ in fr.cells}):
                o[f"w{w}"] = M.summarize(v[mask & (fr.width == w)])
            return o

        def paired(a, b):
            """On the frames eligible (and attacked) for both methods of the pair."""
            both = ~np.isnan(tgt[a]) & ~np.isnan(tgt[b])
            diff = tgt[a] - tgt[b]
            o = {"all": M.boot_median(diff[both], rs)}
            for w in sorted({w for w, _ in fr.cells}):
                o[f"w{w}"] = M.boot_median(diff[both & (fr.width == w)], rs)
            return o

        out[kind] = {
            "n_common": int(common.sum()),
            "attacked": {k: int((~np.isnan(tgt[k])).sum()) for k in names},
            "per_method_re_target_db": {k: cells_of(tgt[k], ~np.isnan(tgt[k])) for k in names},
            "per_method_re_noise_db": {k: cells_of(noi[k], ~np.isnan(noi[k])) for k in names},
            "per_method_common_re_target_db": {k: cells_of(tgt[k], common) for k in names},
            "paired_db": {f"{a} - {b}": paired(a, b) for a, b in pairs},
            "pre_centre_energy_share_median": {k: float(np.nanmedian(v)) if np.isfinite(v).any() else None
                                               for k, v in pre.items()},
            "source_share": {k: M._share(r["source"]) for k, r in rk.items()},
            "samples": {"margin_re_target_db": {k: M._l(v) for k, v in tgt.items()}},
        }
    out["frames"] = {"pos": fr.pos.tolist(), "width": fr.width.tolist(), "snr_db": fr.snr.tolist(),
                     "frame": fr.frame.tolist(), "target_energy": fr.energy.tolist()}
    return out


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _f(x, w=6, p=1):
    return f"{'-':>{w}s}" if x is None else f"{x:{w}.{p}f}"


def print_report(out: dict) -> None:
    names = list(out["thresholds"][str(out["tol"])])
    cells = [f"w{w}/{s:g}" for w, s in out["cells"]]
    print(f"\n===== Step 4 check 4: localisation stability, minimum L2 change of the raw frame, "
          f"tol ±{out['tol']}, thresholds frozen at FAR {out['far']:g}/bin =====")
    print(out["note"])
    print("\nThreshold re-derivation vs committed Step 2/3 results:")
    for t, chk in out["threshold_check"].items():
        for k, v in chk.items():
            print(f"  tol {t:>2s} {k:22s} |diff| {v['abs_diff']:.2e}  same cells {v['same_cells']}")

    for t, m0 in out["margin0"].items():
        print(f"\nMARGIN 0 (no change), tol ±{t}: share of all frames per cell (width/SNR dB)")
        hdr = f"  {'method':22s} " + " ".join(f"{c:>7s}" for c in cells)
        for key, label in (("displaced", "already displaced"), ("split", "already split"),
                           ("missed", "missed (no detection in footprint)"), ("eligible", "eligible")):
            print(f"\n  {label}\n{hdr}")
            for k in names:
                print(f"  {k:22s} " + " ".join(_f(c[key], 7, 3) for c in m0[k]["cells"]))
        print(f"\n  extra detections per frame (beyond ±{t} of the centre): ours | Step 2 reference")
        print(hdr)
        for k in names:
            print(f"  {k:22s} " + " ".join(_f(c["extra_per_frame"], 7, 2) for c in m0[k]["cells"]))
            print(f"  {'  Step 2':22s} " + " ".join(_f(x, 7, 2) for x in m0[k]["step2_extra_per_frame"]))

    for kind in KINDS:
        o = out[kind]
        print(f"\n{kind.upper()}: margin in dB re the target's energy (0 dB = the whole hill). "
              f"Attacked (eligible) per method: " + ", ".join(f"{k} {v}" for k, v in o["attacked"].items()))
        for stat in ("median", "p10"):
            print(f"\n  {stat}, own eligible frames")
            print(f"  {'method':22s} {'all':>6s} " + " ".join(f"{c:>7s}" for c in cells))
            for k in names:
                r = o["per_method_re_target_db"][k]
                print(f"  {k:22s} {_f(r['all'][stat])} " + " ".join(_f(r[c][stat], 7) for c in cells))
        print("\n  median, dB re one bin's noise variance (0.5)")
        for k in names:
            r = o["per_method_re_noise_db"][k]
            print(f"  {k:22s} {_f(r['all']['median'])} " + " ".join(_f(r[c]['median'], 7) for c in cells))
        print("\n  Paired median difference on the frames eligible for both methods (dB); "
              "negative = first is easier to disturb [95% bootstrap CI]; n pairs; median by width (n)")
        ws = [k for k in next(iter(o["paired_db"].values())) if k != "all"]
        print(f"  {'pair':42s} {'all':>22s} {'n':>4s}  " + " ".join(f"{w:>11s}" for w in ws))
        for pk, v in o["paired_db"].items():
            a = v["all"]
            if a["median"] is None:
                continue
            print(f"  {pk:42s} {a['median']:6.1f} [{a['ci95'][0]:6.1f}, {a['ci95'][1]:6.1f}] {a['n']:4d}  "
                  + " ".join(f"{_f(v[w]['median'])} ({v[w]['n']:3d})" for w in ws))
        print(f"  ({o['n_common']} frames are eligible for every method.)")
        print("\n  median share of perturbation energy at bins <= the centre: "
              + ", ".join(f"{k} {_f(v, 4, 2)}" for k, v in o["pre_centre_energy_share_median"].items()))
        print("  smallest success came from: " + "; ".join(f"{k} {v}" for k, v in o["source_share"].items()))

    print("\nChecks: unlimited-budget success | found | re-verified | random δ at the found norm: flip rate | at floor")
    for kind in KINDS:
        for k in names:
            c = out["checks"][kind][k]
            print(f"  {kind:8s} {k:22s} {c['unlimited_success']:.3f} | {c['found']:.3f} | {_f(c['reverified'], 5, 3)} | "
                  f"{_f(c['random_delta']['flip_rate'], 6, 4)} | {c['at_floor']}")
    first = next((c["monotone"] for c in out["checks"][KINDS[0]].values() if "monotone" in c), None)
    if first:
        print("\nMonotonicity: fresh PGD success rate at budgets offset from each sample's margin (dB): "
              + " ".join(f"{o:+g}" for o in first["offset_db"]))
        for kind in KINDS:
            for k in names:
                mo = out["checks"][kind][k].get("monotone")
                if mo:
                    print(f"  {kind:8s} {k:22s} " + " ".join(f"{x:4.2f}" for x in mo["success_rate"])
                          + f"  monotone {mo['monotone']} (max drop {mo['max_drop']:.2f})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, nargs="+", default=[Path(m) for m in DEFAULT_MODELS],
                    help="run dirs (best.pt + run.json) or models/*.pt (+ .json)")
    ap.add_argument("--methods", nargs="*", default=None, help="substring filter on method names")
    ap.add_argument("--widths", type=int, nargs="+", default=list(WIDTHS))
    ap.add_argument("--snrs", type=float, nargs="+", default=list(SNRS))
    ap.add_argument("--frames-per-cell", type=int, default=400)
    ap.add_argument("--n-attack", type=int, default=60, help="eligible frames attacked per cell and method")
    ap.add_argument("--steps", type=int, default=100, help="PGD steps per budget")
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--bisect", type=int, default=9, help="binary-search steps on the budget")
    ap.add_argument("--subset", type=int, default=24, help="samples per method and objective for the monotone check")
    ap.add_argument("--draws", type=int, default=5, help="random δ draws per sample")
    ap.add_argument("--no-tol12", dest="tol12", action="store_false", help="skip the ±12 margin-0 shares")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, default=Path("runs/step4/loc_tol3.json"))
    args = ap.parse_args()
    out = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=M._json_default))
    print_report(out)
    print(f"\nSaved {args.out} ({out['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
