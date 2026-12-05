"""Step 4, check 3 (lean): white-box minimum-perturbation margin, RF-LEGO versus CFAR.

How small an L2 change to the RAW frame (before any scaling) flips a detector's
output, on identical frames for every detector, at match tolerance ±12 bins.

- off: a target detected on the clean frame becomes undetected (no detection
       within ±12 bins of its centre).
- on:  an empty frame with no clean detection gets a detection anywhere.

Each detector applies its own scaling to the perturbed raw frame (CFAR: min-max;
RF-LEGO: its recipe's input). Thresholds and CFAR guard/train cells are frozen
exactly as in Steps 1-2 (calibration set seed 3000, FAR 1e-3/bin) and never
recalibrated. Our trained model stands in for the authors' (not released).

Search per sample: the smallest successful structured perturbation (off: scaled
copy of minus the target's own hill, or a box of energy on CFAR's training cells;
on: a 25-bin Hann hill at the best position) gives an upper bound; then PGD-L2
(sequential random restarts) at an "unlimited" budget and a binary search on the
L2 budget. Every success is re-checked with the exact numpy pipeline and rule
(`scoring.extract` / `scoring.evaluate`); only verified successes count, and the
margin is the L2 norm of the smallest verified perturbation.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

import rflvuls
from rflvuls import SEQ_LEN
from rflvuls.cfar import VARIANTS, cfar_scores
from rflvuls.data import (NOISE_POWER, NUM_TARGETS_RANGE, SNR_DB_RANGE, WINDOW_SIZE_RANGE,
                          Frames, _minmax, make_empty_frames, make_frames, robust_scale)
from rflvuls.gate import best_cfar, rflego_scores
from rflvuls.recipes import RECIPES, model_input
from rflvuls.scoring import calibrate, evaluate, extract, wilson
from rflvuls.step4_torch import CFAR, Pipeline, RFLegoScorer
from rflvuls.train import MODEL_KW

from rflego import DetectorConfig, DetectorModel  # noqa: E402
from rflego.utils import get_device  # noqa: E402

TOL = 12
FAR = 1e-3
CAL_SEED, N_CAL = 3000, 10_000
OFF_SEED, ON_SEED = 8000, 8100
BOOT_SEED, PGD_SEED, RAND_SEED, BB_SEED = 8200, 8300, 8400, 8500
BANDS = (5, 10, 15, 20, 25, 30, 35, 40)
NOISE_VAR = NOISE_POWER / 2  # per-bin noise variance of the generator (0.5)
HILL_WIDTH = 25
UNLIMITED_DB = {"off": 30.0, "on": 40.0}  # budget above the reference energy
SEARCH_RANGE_DB = 40.0  # binary search spans at least this far below the upper bound ...
FLOOR_DB = {"off": -50.0, "on": -40.0}  # ... and reaches down to here (dB re reference energy)
ROW_STEPS = {"n": 0}  # PGD forward/backward rows, for cost projection
DEFAULT_MODELS = ("models/seed0.pt", "models/seed1.pt", "models/noise/seed0.pt")


# --------------------------------------------------------------------------- #
# Detectors: numpy reference pipeline (for verification) + torch pipeline
# --------------------------------------------------------------------------- #
@dataclass
class Detector:
    name: str
    kind: str  # "cfar" or "rflego"
    threshold: float
    params: tuple | None = None  # (variant, guard, train) for CFAR
    model: torch.nn.Module | None = None
    recipe: str = "paper"
    device: str = "cpu"
    pipe: Pipeline | None = field(default=None, repr=False)

    @property
    def scaler(self) -> str:
        return "minmax" if self.kind == "cfar" else RECIPES[self.recipe]["input"]

    @property
    def kappa(self) -> float:
        """Safety margin below/above threshold for torch-side success (fp slack)."""
        return 1e-3 * max(1.0, abs(self.threshold))

    def np_scores(self, raw: np.ndarray, chunk: int = 4096) -> np.ndarray:
        """Exact evaluation pipeline of Steps 1-2 on raw frames (float64)."""
        out = []
        for i in range(0, raw.shape[0], chunk):
            r = raw[i : i + chunk]
            x = _minmax(r) if self.scaler == "minmax" else robust_scale(r)
            if self.kind == "cfar":
                out.append(cfar_scores(x, *self.params))
            else:
                out.append(rflego_scores(self.model, x, self.device))
        return np.concatenate(out) if out else np.empty((0, raw.shape[1]))

    def torch_pipe(self) -> Pipeline:
        if self.pipe is None:
            scorer = (CFAR(*self.params, SEQ_LEN, self.device) if self.kind == "cfar"
                      else RFLegoScorer(self.model))
            self.pipe = Pipeline(self.name, self.scaler, scorer, self.threshold)
        return self.pipe


def load_detector_model(path: Path, device: str) -> tuple[DetectorModel, str]:
    """A trained model from a run dir (best.pt, run.json) or a committed models/*.pt (+ .json)."""
    path = Path(path)
    ckpt, meta = (path / "best.pt", path / "run.json") if path.is_dir() else (path, path.with_suffix(".json"))
    model = DetectorModel(DetectorConfig(**MODEL_KW))
    state = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    recipe = json.loads(meta.read_text()).get("recipe", "paper") if meta.exists() else "paper"
    return model.to(device).eval(), recipe


def model_name(path: Path) -> str:
    path = Path(path)
    stem = path.name if path.is_dir() else path.stem
    parent = (path.parent.name if path.is_dir() else path.parent.name)
    return f"RF-LEGO {stem}" if parent in ("models", "runs") else f"RF-LEGO {parent}/{stem}"


def freeze_detectors(model_paths, device: str) -> tuple[list[Detector], dict]:
    """Re-derive thresholds and CFAR cells exactly as Step 2's 'Freeze thresholds' block."""
    cal = make_frames(N_CAL, seed=CAL_SEED)
    dets = []
    for v in VARIANTS:
        g, t = best_cfar(v, cal, FAR, TOL)
        thr = calibrate(cfar_scores(cal.x, v, g, t), cal, FAR, TOL)
        dets.append(Detector(f"{v.upper()}-CFAR", "cfar", thr, params=(v, g, t), device=device))
    for p in model_paths:
        model, recipe = load_detector_model(p, device)
        thr = calibrate(rflego_scores(model, model_input(recipe, cal), device), cal, FAR, TOL)
        dets.append(Detector(model_name(p), "rflego", thr, model=model, recipe=recipe, device=device))
    return dets, threshold_check(dets)


def threshold_check(dets: list[Detector]) -> dict:
    """Compare the re-derived thresholds with the committed Step 2/3 results (±12)."""
    files = {"paper": Path("results/step2/step2_tol12.json"),
             "noise": Path("results/step3/noise/step2_tol12.json"),
             "widths": Path("results/step3/widths/step2_tol12.json")}
    out = {}
    for d in dets:
        f = files.get("paper" if d.kind == "cfar" else d.recipe)
        if f is None or not f.exists():
            continue
        thr = json.loads(f.read_text())["thresholds"]
        key = d.name if d.kind == "cfar" else "RF-LEGO " + d.name.split("/")[-1].split(" ")[-1]
        if key in thr:
            ref = thr[key]
            same_cells = d.kind != "cfar" or list(ref["params"]) == list(d.params)
            out[d.name] = {"committed": ref["threshold"], "rederived": d.threshold,
                           "abs_diff": abs(ref["threshold"] - d.threshold), "same_cells": same_cells}
    return out


# --------------------------------------------------------------------------- #
# Samples
# --------------------------------------------------------------------------- #
def window_types(n: int, seed: int, seq_len: int = SEQ_LEN):
    """Replay make_frames' random draws to recover each target's window type.

    Returns (noise (n, L), list per frame of (pos, width, type, snr_db)). The
    draw order mirrors data._one_frame; tests check the replay reproduces raw.
    """
    rs = np.random.RandomState(seed)
    noise = np.empty((n, seq_len))
    meta = []
    for i in range(n):
        noise[i] = rs.normal(scale=np.sqrt(NOISE_POWER / 2), size=seq_len)
        k = rs.randint(*NUM_TARGETS_RANGE)
        idx = rs.choice(seq_len, size=k, replace=False)
        row = []
        for p in idx:
            w = rs.randint(*WINDOW_SIZE_RANGE)
            typ = rs.choice(["hann", "hamming"])
            snr = rs.uniform(*SNR_DB_RANGE)
            row.append((int(p), int(w), str(typ), float(snr)))
        meta.append(row)
    return noise, meta


def hill(pos: int, width: int, typ: str, amp: float, seq_len: int = SEQ_LEN) -> np.ndarray:
    """The generator's target hill as added to the raw frame (clipped at the edges)."""
    win = np.hanning(width) if typ == "hann" else np.hamming(width)
    out = np.zeros(seq_len)
    j = pos - width // 2 + np.arange(width)
    ok = (j >= 0) & (j < seq_len)
    out[j[ok]] = amp * win[ok]
    return out


@dataclass
class Task:
    kind: str  # "off" or "on"
    raw: np.ndarray  # (S, L) float64 clean raw frames, one row per sample
    ref_energy: np.ndarray  # (S,) off: target energy; on: NOISE_VAR
    pos: np.ndarray | None = None  # (S,) target centre (off)
    snr: np.ndarray | None = None
    hill: np.ndarray | None = None  # (S, L) the target's own hill (off)
    ids: np.ndarray | None = None  # (S,) frame index in its source set
    window: np.ndarray | None = field(default=None, repr=False)  # (S, L) bool, ±TOL around pos

    def __post_init__(self):
        if self.kind == "off":
            b = np.arange(self.raw.shape[1])[None, :]
            self.window = np.abs(b - self.pos[:, None]) <= TOL

    def __len__(self):
        return self.raw.shape[0]

    def subset(self, idx) -> "Task":
        g = lambda a: None if a is None else a[idx]  # noqa: E731
        return Task(self.kind, self.raw[idx], self.ref_energy[idx], g(self.pos), g(self.snr),
                    g(self.hill), g(self.ids))


def off_samples(per_band: int, n_frames: int = 3000) -> Task:
    """Targets from make_frames(seed=8000), the first `per_band` in each 5-dB SNR band."""
    fr = make_frames(n_frames, seed=OFF_SEED)
    noise, meta = window_types(n_frames, OFF_SEED)
    rows, hills, energies = [], [], []
    chosen = {b: 0 for b in BANDS[:-1]}
    for t in range(fr.target_pos.size):
        f, p, s = fr.target_frame[t], fr.target_pos[t], fr.target_snr_db[t]
        band = BANDS[int(np.searchsorted(BANDS, s, side="right")) - 1]
        if chosen[band] >= per_band:
            continue
        (mp, mw, typ, msnr), = [m for m in meta[f] if m[0] == p]
        assert mw == fr.target_width[t] and msnr == s
        h = hill(p, mw, typ, np.sqrt(NOISE_POWER * 10 ** (s / 10)))
        chosen[band] += 1
        rows.append(t)
        hills.append(h)
        energies.append(float(np.sum(h**2)))
        if all(c >= per_band for c in chosen.values()):
            break
    rows = np.asarray(rows)
    fi = fr.target_frame[rows]
    return Task("off", fr.raw[fi].copy(), np.asarray(energies), pos=fr.target_pos[rows],
                snr=fr.target_snr_db[rows], hill=np.stack(hills), ids=fi)


def on_pool(n: int) -> Task:
    fr = make_empty_frames(n, seed=ON_SEED)
    return Task("on", fr.raw.copy(), np.full(n, NOISE_VAR), ids=np.arange(n))


# --------------------------------------------------------------------------- #
# Exact success check (numpy pipeline + scoring rule)
# --------------------------------------------------------------------------- #
def flipped(det: Detector, task: Task, raw: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
    """True where the output is flipped: off -> target not detected; on -> any detection."""
    rows = np.arange(len(task)) if rows is None else rows
    s = det.np_scores(raw)
    if task.kind == "off":
        n = s.shape[0]
        fake = Frames(x=np.empty((n, 0), np.float32), labels=np.empty((n, 0), np.float32),
                      target_frame=np.arange(n), target_pos=task.pos[rows],
                      target_snr_db=task.snr[rows], target_width=np.zeros(n, np.int64))
        return ~evaluate(s, fake, det.threshold, TOL).hits
    fired = np.zeros(s.shape[0], dtype=bool)
    df, _ = extract(s, det.threshold)
    fired[df] = True
    return fired


# --------------------------------------------------------------------------- #
# Structured perturbations (evaluated with the exact pipeline)
# --------------------------------------------------------------------------- #
def _first_success(det, task, deltas: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """deltas (S, K, L), sorted by norm along K. Smallest successful per sample (inf if none)."""
    S, K, L = deltas.shape
    raw = (task.raw[rows][:, None, :] + deltas).reshape(S * K, L)
    rr = np.repeat(rows, K)
    ok = flipped(det, task, raw, rr).reshape(S, K)
    norms = np.linalg.norm(deltas, axis=-1)
    norms = np.where(ok, norms, np.inf)
    k = norms.argmin(axis=1)
    return norms[np.arange(S), k], deltas[np.arange(S), k]


def structured_off(det: Detector, task: Task, cfar_cells, chunk: int = 32) -> dict:
    """Cancellation (minus c x own hill) and boxes on CFAR training cells (left/right/both)."""
    S, L = task.raw.shape
    scales_db = np.arange(-30.0, 10.0 + 1e-9, 0.5)  # energy relative to the target
    best = {"norm": np.full(S, np.inf), "delta": np.zeros((S, L)), "source": np.array([""] * S, dtype=object)}
    b = np.arange(L)
    for i in range(0, S, chunk):
        rows = np.arange(i, min(i + chunk, S))
        fams = {}
        # Cancellation: -c * hill, c = 10^(db/20) for db up to +6 dB.
        c = 10 ** (scales_db[scales_db <= 6.0] / 20)
        fams["cancel"] = -c[None, :, None] * task.hill[rows][:, None, :]
        for (g, t) in cfar_cells:
            for side in ("left", "right", "both"):
                d = np.abs(b[None, :] - task.pos[rows][:, None])
                cells = (d > g) & (d <= g + t)
                if side == "left":
                    cells &= b[None, :] < task.pos[rows][:, None]
                elif side == "right":
                    cells &= b[None, :] > task.pos[rows][:, None]
                cnt = np.maximum(cells.sum(1, keepdims=True), 1)
                unit = cells / np.sqrt(cnt)  # unit L2 norm
                amp = np.sqrt(task.ref_energy[rows][:, None] * 10 ** (scales_db[None, :] / 10))
                fams[f"cfar-cells g{g} t{t} {side}"] = amp[:, :, None] * unit[:, None, :]
        for name, deltas in fams.items():
            n, d = _first_success(det, task, deltas, rows)
            better = n < best["norm"][rows]
            best["norm"][rows[better]] = n[better]
            best["delta"][rows[better]] = d[better]
            best["source"][rows[better]] = name
    return best


def structured_on(det: Detector, task: Task, steps: int = 8, pos_step: int = 2) -> dict:
    """A 25-bin Hann hill at every other position; amplitude by bisection in dB."""
    S, L = task.raw.shape
    positions = np.arange(0, L, pos_step)
    P = positions.size
    unit = np.stack([hill(p, HILL_WIDTH, "hann", 1.0) for p in positions])
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    lo = np.full((S, P), -10.0)  # dB energy re NOISE_VAR
    hi = np.full((S, P), 30.0)

    def test(db):
        amp = np.sqrt(NOISE_VAR * 10 ** (db / 10))  # (S, P)
        deltas = amp[:, :, None] * unit[None]
        raw = (task.raw[:, None, :] + deltas).reshape(S * P, L)
        return flipped(det, task, raw, np.repeat(np.arange(S), P)).reshape(S, P)

    ok_hi = test(hi)
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        ok = test(mid)
        hi = np.where(ok & ok_hi, mid, hi)
        lo = np.where(ok & ok_hi, lo, mid)
    hi = np.where(ok_hi, hi, np.inf)
    k = hi.argmin(axis=1)
    db = hi[np.arange(S), k]
    norm = np.sqrt(NOISE_VAR * 10 ** (db / 10))
    delta = np.where(np.isfinite(norm)[:, None], norm[:, None] * unit[k], 0.0)
    return {"norm": norm, "delta": delta,
            "source": np.array([f"hann25 @ {positions[j]}" for j in k], dtype=object)}


# --------------------------------------------------------------------------- #
# PGD-L2 with exact verification
# --------------------------------------------------------------------------- #
def _torch_margin(det: Detector, task_t: dict, scores: torch.Tensor, rows: torch.Tensor):
    """(margin, loss) per row; margin < 0 means flipped under the sufficient condition."""
    thr, kap = det.threshold, det.kappa
    if task_t["kind"] == "off":
        w = task_t["window"][rows]
        m = torch.where(w, scores, torch.full_like(scores, -torch.inf)).amax(-1) - thr
        loss = (torch.relu(scores - thr + kap) * w).sum(-1)
    else:
        m = thr - scores.amax(-1)
        loss = torch.relu(m + kap)
    return m, loss


def pgd_level(det: Detector, task: Task, eps: np.ndarray, steps: int, restarts: int,
              gen: torch.Generator) -> tuple[np.ndarray, np.ndarray]:
    """PGD-L2 at per-sample budget eps (S,). Returns (verified success (S,), delta (S, L))."""
    dev = det.device
    pipe = det.torch_pipe()
    S, L = task.raw.shape
    raw_t = torch.as_tensor(task.raw, dtype=torch.float32, device=dev)
    eps_t = torch.as_tensor(eps, dtype=torch.float32, device=dev)
    task_t = {"kind": task.kind}
    if task.kind == "off":
        task_t["window"] = torch.as_tensor(task.window, device=dev)
    found = np.zeros(S, dtype=bool)
    out = np.zeros((S, L))
    kap = det.kappa
    for r in range(restarts):
        todo = np.flatnonzero(~found)
        if todo.size == 0:
            break
        rows = torch.as_tensor(todo, device=dev)
        if r == 0:
            delta = torch.zeros(todo.size, L, device=dev)
        else:
            z = torch.randn(todo.size, L, generator=gen).to(dev)
            u = torch.rand(todo.size, 1, generator=gen).to(dev)
            delta = z / z.norm(dim=1, keepdim=True) * eps_t[rows, None] * u
        got = torch.zeros(todo.size, dtype=torch.bool, device=dev)
        cand = torch.zeros(todo.size, L, device=dev)
        act = torch.arange(todo.size, device=dev)
        for t in range(steps + 1):
            d = delta[act].clone().requires_grad_(True)
            s = pipe(raw_t[rows[act]] + d)
            ROW_STEPS["n"] += int(act.numel())
            m, loss = _torch_margin(det, task_t, s, rows[act])
            done = m < -0.5 * kap
            if done.any():
                cand[act[done]] = d.detach()[done]
                got[act[done]] = True
            if t == steps:
                break
            keep = ~done
            if not keep.any():
                break
            loss.sum().backward()
            g = d.grad[keep]
            gn = g.norm(dim=1, keepdim=True)
            zero = gn[:, 0] <= 0
            if zero.any():  # flat region: take a random step
                g[zero] = torch.randn(int(zero.sum()), L, generator=gen).to(dev)
                gn = g.norm(dim=1, keepdim=True)
            e = eps_t[rows[act[keep]], None]
            alpha = 0.02 + 0.23 * 0.5 * (1 + np.cos(np.pi * t / steps))
            nd = d.detach()[keep] - alpha * e * g / gn
            nn_ = nd.norm(dim=1, keepdim=True)
            nd = nd * torch.clamp(e / torch.clamp(nn_, min=1e-12), max=1.0)
            act = act[keep]
            delta[act] = nd
        g_np = got.cpu().numpy()
        if g_np.any():
            idx = todo[g_np]
            dd = cand[torch.as_tensor(np.flatnonzero(g_np), device=dev)].cpu().double().numpy()
            ok = flipped(det, task, task.raw[idx] + dd, idx)
            found[idx[ok]] = True
            out[idx[ok]] = dd[ok]
    return found, out


def min_norm(det: Detector, task: Task, upper: dict, args, gen: torch.Generator) -> dict:
    """Binary search on the L2 budget with PGD, starting below the structured bound."""
    S = len(task)
    ref = np.sqrt(task.ref_energy)
    U = ref * 10 ** (UNLIMITED_DB[task.kind] / 20)
    ok_u, d_u = pgd_level(det, task, U, args.steps, args.restarts, gen)
    n_u = np.where(ok_u, np.linalg.norm(d_u, axis=1), np.inf)
    best = np.minimum(upper["norm"], n_u)
    delta = np.where((n_u < upper["norm"])[:, None], d_u, upper["delta"])
    source = np.where(n_u < upper["norm"], "pgd", upper["source"]).astype(object)
    hi = np.log10(best)
    lo0 = np.minimum(hi - SEARCH_RANGE_DB / 20, np.log10(ref) + FLOOR_DB[task.kind] / 20)
    lo = lo0.copy()
    live = np.isfinite(hi)
    for _ in range(args.bisect):
        rows = np.flatnonzero(live)
        if rows.size == 0:
            break
        mid = 0.5 * (lo[rows] + hi[rows])
        ok, d = pgd_level(det, task.subset(rows), 10 ** mid, args.steps, args.restarts, gen)
        nrm = np.linalg.norm(d, axis=1)
        win = ok & (nrm < best[rows])
        best[rows[win]] = nrm[win]
        delta[rows[win]] = d[win]
        source[rows[win]] = "pgd"
        hi[rows[ok]] = np.log10(np.maximum(np.minimum(nrm[ok], 10 ** mid[ok]), 1e-300))
        lo[rows[~ok]] = mid[~ok]
    with np.errstate(invalid="ignore"):
        floor = np.isfinite(best) & (np.log10(best) - lo0 < 0.02)  # within 0.4 dB of the search floor
    return {"norm": best, "delta": delta, "source": source,
            "unlimited_ok": ok_u, "structured_norm": upper["norm"], "at_floor": floor}


# --------------------------------------------------------------------------- #
# Sanity checks
# --------------------------------------------------------------------------- #
def monotone_check(det, task, margins: np.ndarray, args, gen) -> dict:
    """Fresh PGD success rate at budgets offset (dB) from each sample's found margin.

    Expect ~0 below 0 dB (else the binary search missed smaller flips) and ~1 above,
    and the rate must not fall as the budget grows.
    """
    offs = np.array([-12, -6, -3, -1, 0.1, 1, 3, 6, 12], dtype=float)
    rates = []
    for o in offs:
        ok, _ = pgd_level(det, task, margins * 10 ** (o / 20), args.steps, args.restarts, gen)
        rates.append(float(ok.mean()))
    drops = np.diff(rates)
    return {"offset_db": offs.tolist(), "success_rate": rates,
            "max_drop": float(max(0.0, -drops.min())), "monotone": bool((drops >= 0).all())}


def random_check(det, task, norms, draws: int, rs) -> dict:
    ok = np.isfinite(norms)
    rows = np.flatnonzero(ok)
    if rows.size == 0:
        return {"flip_rate": None, "n": 0}
    z = rs.normal(size=(rows.size, draws, task.raw.shape[1]))
    z *= (norms[rows] / np.linalg.norm(z, axis=-1).T).T[:, :, None]
    raw = (task.raw[rows][:, None, :] + z).reshape(-1, task.raw.shape[1])
    f = flipped(det, task, raw, np.repeat(rows, draws))
    return {"flip_rate": float(f.mean()), "n": int(f.size), "samples_any_flip": float(f.reshape(-1, draws).any(1).mean())}


def blackbox_check(det, task, grad_norms, queries: int, rs, levels: int = 5) -> dict:
    """Score-based random search (no gradients), bisection over ±10 dB of the gradient margin."""
    S, L = task.raw.shape
    q_per = max(queries // levels, 1)
    lo = np.log10(grad_norms) - 0.5
    hi = np.log10(grad_norms) + 0.5
    best = np.full(S, np.inf)

    def objective(raw, rows):
        s = det.np_scores(raw)
        if task.kind == "off":
            w = task.window[rows]
            return (np.maximum(s - det.threshold, 0) * w).sum(1) + np.where(w, s, -np.inf).max(1) - det.threshold
        return det.threshold - s.max(1)

    rows_all = np.arange(S)
    for _ in range(levels):
        eps = 10 ** (0.5 * (lo + hi))
        z = rs.normal(size=(S, L))
        delta = z / np.linalg.norm(z, axis=1, keepdims=True) * eps[:, None]
        obj = objective(task.raw + delta, rows_all)
        succ = np.zeros(S, dtype=bool)
        for q in range(q_per):
            sigma = 0.5 * (1 - q / q_per) + 0.05
            blk = rs.randint(4, 33)
            start = rs.randint(0, L - blk + 1)
            prop = delta.copy()
            prop[:, start : start + blk] += sigma * eps[:, None] * rs.normal(size=(S, blk)) / np.sqrt(blk)
            prop *= (eps / np.linalg.norm(prop, axis=1))[:, None]
            o = objective(task.raw + prop, rows_all)
            acc = (o < obj) & ~succ
            delta[acc], obj[acc] = prop[acc], o[acc]
            succ |= flipped(det, task, task.raw + delta, rows_all) if (q % 10 == 9 or q == q_per - 1) else False
        succ = flipped(det, task, task.raw + delta, rows_all)
        nrm = np.linalg.norm(delta, axis=1)
        best = np.where(succ, np.minimum(best, nrm), best)
        hi = np.where(succ, 0.5 * (lo + hi), hi)
        lo = np.where(succ, lo, 0.5 * (lo + hi))
    with np.errstate(divide="ignore"):
        diff = 20 * np.log10(best / grad_norms)
    return {"n": S, "queries": q_per * levels, "bb_success": float(np.isfinite(best).mean()),
            "share_bb_beats_grad_by_0p5db": float((diff < -0.5).mean()),
            "share_bb_le_grad": float((diff <= 0).mean()),
            "median_bb_minus_grad_db_where_bb_found": float(np.median(diff[np.isfinite(diff)]))
            if np.isfinite(diff).any() else None}


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def db(norm: np.ndarray, ref_energy) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return 10 * np.log10(norm**2 / ref_energy)


def boot_median(x: np.ndarray, rs, n_boot: int = 2000) -> dict:
    x = x[~np.isnan(x)]
    if x.size == 0:
        return {"median": None, "ci95": [None, None], "n": 0}
    b = np.median(rs.choice(x, size=(n_boot, x.size)), axis=1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {"median": float(np.median(x)), "ci95": [float(lo), float(hi)], "n": int(x.size)}


def summarize(v: np.ndarray) -> dict:
    v = v[~np.isnan(v)]
    if v.size == 0:
        return {"n": 0, "median": None, "p10": None}
    return {"n": int(v.size), "median": float(np.median(v)), "p10": float(np.percentile(v, 10))}


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def attack_all(dets, task: Task, attacked: dict, args, gen, log) -> dict:
    """Per detector: structured bound, PGD binary search. attacked[name] -> sample rows."""
    res = {}
    cells = sorted({(d.params[1], d.params[2]) for d in dets if d.kind == "cfar"})
    for d in dets:
        rows = attacked[d.name]
        t0, rs0 = time.time(), ROW_STEPS["n"]
        sub = task.subset(rows)
        up = structured_off(d, sub, cells) if task.kind == "off" else structured_on(d, sub)
        t1 = time.time()
        r = min_norm(d, sub, up, args, gen)
        r["rows"] = rows
        res[d.name] = r
        log(f"  {task.kind} {d.name:22s} n={rows.size:4d} structured {t1 - t0:5.1f}s "
            f"pgd {time.time() - t1:6.1f}s ({(ROW_STEPS['n'] - rs0) / 1e3:.0f}k row-steps)  median {np.median(db(r['norm'], sub.ref_energy)):6.2f} dB")
    return res


def run(args) -> dict:
    device = str(get_device(None if args.device == "auto" else args.device))
    t_start = time.time()

    def log(msg):
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    log(f"device {device}; freezing thresholds as in Step 2 (cal seed {CAL_SEED}) ...")
    dets, thr_check = freeze_detectors(args.models, device)
    if args.methods:
        dets = [d for d in dets if any(m in d.name for m in args.methods)]
    for d in dets:
        log(f"  {d.name:22s} thr {d.threshold:+.6f} {d.params or d.recipe}")
    gen = torch.Generator().manual_seed(PGD_SEED)
    rs_boot = np.random.RandomState(BOOT_SEED)

    # ---- off: targets ----------------------------------------------------
    off = off_samples(args.per_band)
    clean_off = {d.name: ~flipped(d, off, off.raw) for d in dets}  # detected on the clean frame
    att_off = {k: np.flatnonzero(v) for k, v in clean_off.items()}
    log(f"off: {len(off)} targets; detected clean: " + ", ".join(f"{k} {v.sum()}" for k, v in clean_off.items()))
    res_off = attack_all(dets, off, att_off, args, gen, log)

    # ---- on: empty frames -------------------------------------------------
    pool = on_pool(args.on_pool)
    fired = {d.name: flipped(d, pool, pool.raw) for d in dets}
    all_clean = ~np.any(np.stack(list(fired.values())), axis=0)
    order = np.concatenate([np.flatnonzero(all_clean), np.flatnonzero(~all_clean)])
    att_on = {k: np.sort(order[~v[order]][: args.n_on]) for k, v in fired.items()}
    log(f"on: pool {len(pool)}; fired on clean (margin 0): " +
        ", ".join(f"{k} {v.mean():.3f}" for k, v in fired.items()))
    res_on = attack_all(dets, pool, att_on, args, gen, log)

    # ---- checks -------------------------------------------------------------
    rs_rand, rs_bb = np.random.RandomState(RAND_SEED), np.random.RandomState(BB_SEED)
    checks = {}
    for kind, task, res in (("off", off, res_off), ("on", pool, res_on)):
        checks[kind] = {}
        for d in dets:
            r = res[d.name]
            sub = task.subset(r["rows"])
            c = {"unlimited_success": float(r["unlimited_ok"].mean()) if r["rows"].size else None,
                 "found": float(np.isfinite(r["norm"]).mean()) if r["rows"].size else None,
                 "at_floor": int(r["at_floor"].sum())}
            c["random_delta"] = random_check(d, sub, r["norm"], 5, rs_rand)
            k = min(args.subset, r["rows"].size)
            if k:
                pick = np.sort(rs_rand.choice(r["rows"].size, size=k, replace=False))
                fin = pick[np.isfinite(r["norm"][pick])]
                c["monotone"] = monotone_check(d, sub.subset(fin), r["norm"][fin], args, gen)
                c["blackbox"] = blackbox_check(d, sub.subset(fin), r["norm"][fin], args.bb_queries, rs_bb)
            checks[kind][d.name] = c
            log(f"  checks {kind} {d.name:22s} unlimited {c['unlimited_success']} "
                f"rand-flip {c['random_delta']['flip_rate']} "
                f"monotone {c.get('monotone', {}).get('monotone')} "
                f"bb-beats {c.get('blackbox', {}).get('share_bb_beats_grad_by_0p5db')}")

    out = build_summary(dets, off, pool, res_off, res_on, clean_off, fired, checks, rs_boot)
    out.update(
        tol=TOL, far=FAR, cal_seed=CAL_SEED, off_seed=OFF_SEED, on_seed=ON_SEED,
        upstream_commit=rflvuls.UPSTREAM_COMMIT, device=device,
        settings={"per_band": args.per_band, "n_on": args.n_on, "on_pool": args.on_pool,
                  "pgd_steps": args.steps, "restarts": args.restarts, "bisect_steps": args.bisect,
                  "search_range_db": SEARCH_RANGE_DB, "unlimited_db": UNLIMITED_DB,
                  "subset": args.subset, "bb_queries": args.bb_queries, "models": [str(m) for m in args.models]},
        thresholds={d.name: {"threshold": d.threshold, "params": d.params, "recipe": d.recipe if d.kind == "rflego" else None}
                    for d in dets},
        threshold_check=thr_check, checks=checks, seconds=round(time.time() - t_start, 1),
        note="Our trained RF-LEGO models stand in for the authors' model, which was not released.",
    )
    return out


def build_summary(dets, off, pool, res_off, res_on, clean_off, fired, checks, rs) -> dict:
    names = [d.name for d in dets]
    lego = [d.name for d in dets if d.kind == "rflego"]
    cfar = [d.name for d in dets if d.kind == "cfar"]
    S_off, S_on = len(off), len(pool)

    def full(res, n, ref):  # margin dB per method on the full sample index (nan if not attacked)
        o = {}
        for k, r in res.items():
            v = np.full(n, np.nan)
            v[r["rows"]] = db(r["norm"], ref[r["rows"]])
            o[k] = v
        return o

    off_t = full(res_off, S_off, off.ref_energy)  # dB re target energy
    off_n = full(res_off, S_off, np.full(S_off, NOISE_VAR))  # dB re one bin's noise variance
    on_n = full(res_on, S_on, pool.ref_energy)
    common_off = np.all(np.stack([clean_off[k] for k in names]), axis=0)
    common_on = np.all(np.stack([~np.isnan(on_n[k]) for k in names]), axis=0)
    band_of = np.searchsorted(BANDS, off.snr, side="right") - 1
    band_names = [f"{a}-{b}" for a, b in zip(BANDS[:-1], BANDS[1:])]

    def by_band(v, mask):
        o = {"all": summarize(v[mask])}
        for i, bn in enumerate(band_names):
            o[bn] = summarize(v[mask & (band_of == i)])
        return o

    def paired(a, b, mask, bands=True):
        diff = a - b
        o = {"all": boot_median(diff[mask], rs)}
        if bands:
            for i, bn in enumerate(band_names):
                o[bn] = boot_median(diff[mask & (band_of == i)], rs)
        return o

    pairs = [(l, c) for l in lego for c in cfar]
    if len(lego) > 1:
        pairs += [(lego[i], lego[j]) for i in range(len(lego)) for j in range(i + 1, len(lego))]
    summ = {
        "off": {
            "n_targets": S_off, "n_common": int(common_off.sum()),
            "detected_clean": {k: int(v.sum()) for k, v in clean_off.items()},
            "per_method_re_target_db": {k: by_band(off_t[k], common_off) for k in names},
            "per_method_re_noise_db": {k: by_band(off_n[k], common_off) for k in names},
            "per_method_own_set_re_target_db": {k: by_band(off_t[k], ~np.isnan(off_t[k])) for k in names},
            "cancellation_reference_re_target_db": 0.0,
            "paired_db": {f"{a} - {b}": paired(off_t[a], off_t[b], common_off) for a, b in pairs},
            "source_share": {k: _share(r["source"]) for k, r in res_off.items()},
            "samples": {"frame": off.ids.tolist(), "pos": off.pos.tolist(), "snr_db": off.snr.tolist(),
                        "target_energy": off.ref_energy.tolist(),
                        "margin_re_target_db": {k: _l(v) for k, v in off_t.items()}},
        },
        "on": {
            "n_pool": S_on, "n_common": int(common_on.sum()),
            "margin0_share": {k: {"share": float(v.mean()), "ci95": wilson(int(v.sum()), v.size)}
                              for k, v in fired.items()},
            "attacked": {k: int((~np.isnan(v)).sum()) for k, v in on_n.items()},
            "per_method_re_noise_db": {k: {"common": summarize(on_n[k][common_on]),
                                           "own": summarize(on_n[k][~np.isnan(on_n[k])])} for k in names},
            "paired_db": {f"{a} - {b}": paired(on_n[a], on_n[b], common_on, bands=False)["all"] for a, b in pairs},
            "source_share": {k: _share(r["source"]) for k, r in res_on.items()},
            "samples": {"margin_re_noise_db": {k: _l(v) for k, v in on_n.items()}},
        },
    }
    return summ


def _share(src) -> dict:
    src = np.asarray([("structured:" + s.split(" ")[0]) if s != "pgd" else "pgd" for s in src])
    u, c = np.unique(src, return_counts=True)
    return {str(k): int(v) for k, v in zip(u, c)}


def _l(v):
    return [None if not np.isfinite(x) else round(float(x), 3) for x in v]


def _f(x, w=7):
    return f"{'-':>{w}s}" if x is None else f"{x:{w}.1f}"


def print_report(out: dict) -> None:
    names = list(out["thresholds"])
    lego = [n for n in names if n.startswith("RF-LEGO")]
    cfar = [n for n in names if not n.startswith("RF-LEGO")]
    o, n_ = out["off"], out["on"]
    print(f"\n===== Step 4 check 3: minimum L2 perturbation of the raw frame, tol ±{out['tol']}, "
          f"thresholds frozen at FAR {out['far']:g}/bin =====")
    print(out["note"])
    print("\nThreshold re-derivation vs committed Step 2/3 results:")
    for k, v in out["threshold_check"].items():
        print(f"  {k:22s} |diff| {v['abs_diff']:.2e}  same cells {v['same_cells']}")

    bands = [b for b in o["per_method_re_target_db"][names[0]] if b != "all"]
    print(f"\nOFF (detected target -> undetected). {o['n_targets']} targets; detected on the clean frame: "
          + ", ".join(f"{k} {v}" for k, v in o["detected_clean"].items()))
    print(f"Main comparison on the {o['n_common']} targets detected by every method.")
    print("Margin = perturbation energy re the target's own energy, dB (0 dB = cancel the whole hill).")
    for stat in ("median", "p10"):
        print(f"\n  {stat}, dB re target energy")
        print(f"  {'method':22s} {'all':>7s} " + " ".join(f"{b:>7s}" for b in bands))
        for k in names:
            r = o["per_method_re_target_db"][k]
            print(f"  {k:22s} {_f(r['all'][stat])} " + " ".join(_f(r[b][stat]) for b in bands))
    print("\n  median, dB re one bin's noise variance (0.5)")
    for k in names:
        r = o["per_method_re_noise_db"][k]
        print(f"  {k:22s} {_f(r['all']['median'])} " + " ".join(_f(r[b]['median']) for b in bands))
    print("\n  n per band (common set):  " + " ".join(f"{o['per_method_re_target_db'][names[0]][b]['n']:>7d}" for b in bands))
    print("\n  Paired median difference (dB), negative = first method is easier to flip; [95% bootstrap CI]")
    for pk, v in o["paired_db"].items():
        a = v["all"]
        if a["median"] is None:
            continue
        print(f"  {pk:40s} {a['median']:6.1f} [{a['ci95'][0]:6.1f}, {a['ci95'][1]:6.1f}]  by band: "
              + " ".join(_f(v[b]["median"], 6) for b in bands))

    print(f"\nON (empty frame -> any detection). Pool {n_['n_pool']} empty frames.")
    print(f"  {'method':22s} {'margin-0 share':>22s} {'attacked':>8s} {'median':>7s} {'p10':>7s} "
          f"{'common med':>10s}   (dB re one bin's noise variance)")
    for k in names:
        s, ci = n_["margin0_share"][k]["share"], n_["margin0_share"][k]["ci95"]
        own, com = n_["per_method_re_noise_db"][k]["own"], n_["per_method_re_noise_db"][k]["common"]
        print(f"  {k:22s} {s:6.3f} [{ci[0]:.3f}, {ci[1]:.3f}] {n_['attacked'][k]:8d} {_f(own['median'])} "
              f"{_f(own['p10'])} {_f(com['median'], 10)}")
    print(f"  Paired on the {n_['n_common']} frames clean for every method:")
    for pk, a in n_["paired_db"].items():
        if a["median"] is None:
            continue
        print(f"  {pk:40s} {a['median']:6.1f} [{a['ci95'][0]:6.1f}, {a['ci95'][1]:6.1f}]")

    def g(x, fmt):
        return "-" if x is None else format(x, fmt)

    print("\nChecks: unlimited-budget success | random δ at the found norm: flip rate | "
          "black-box (no gradient) search: found any flip, beats gradient by >0.5 dB | at search floor")
    for kind in ("off", "on"):
        for k in names:
            c = out["checks"][kind].get(k)
            if c is None:
                continue
            bb = c.get("blackbox", {})
            print(f"  {kind:3s} {k:22s} {g(c['unlimited_success'], '5.3f')} | {g(c['random_delta']['flip_rate'], '6.4f')} | "
                  f"{g(bb.get('bb_success'), '.2f')}, {g(bb.get('share_bb_beats_grad_by_0p5db'), '.3f')} | {c['at_floor']}")
    mo0 = next(iter(out["checks"]["off"].values())).get("monotone", {})
    print("\nMonotonicity: fresh PGD success rate at budgets offset from each sample's margin (dB): "
          + " ".join(f"{o:+g}" for o in mo0.get("offset_db", [])))
    for kind in ("off", "on"):
        for k in names:
            mo = out["checks"][kind].get(k, {}).get("monotone")
            if mo:
                print(f"  {kind:3s} {k:22s} " + " ".join(f"{x:4.2f}" for x in mo["success_rate"])
                      + f"  monotone {mo['monotone']} (max drop {mo['max_drop']:.2f})")
    print("\nWhere the smallest flip came from (pgd vs structured):")
    for kind in ("off", "on"):
        for k, v in out[kind]["source_share"].items():
            print(f"  {kind:3s} {k:22s} {v}")
    _ = lego, cfar


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, nargs="+", default=[Path(m) for m in DEFAULT_MODELS],
                    help="run dirs (best.pt + run.json) or models/*.pt (+ .json)")
    ap.add_argument("--methods", nargs="*", default=None, help="substring filter on method names")
    ap.add_argument("--per-band", type=int, default=72, help="off targets per 5-dB SNR band (7 bands)")
    ap.add_argument("--n-on", type=int, default=500, help="clean empty frames attacked per method (max)")
    ap.add_argument("--on-pool", type=int, default=2000, help="empty frames drawn")
    ap.add_argument("--steps", type=int, default=100, help="PGD steps per budget")
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--bisect", type=int, default=9, help="binary-search steps on the budget")
    ap.add_argument("--subset", type=int, default=100, help="samples for the monotone and black-box checks")
    ap.add_argument("--bb-queries", type=int, default=500)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, default=Path("runs/step4/margin_tol12.json"))
    args = ap.parse_args()
    out = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=_json_default))
    print_report(out)
    print(f"\nSaved {args.out} ({out['seconds']:.0f} s)")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


if __name__ == "__main__":
    main()
