"""Example figures for docs/research-summary.md, rendered from the committed models.

Each figure shows one real frame, scored by the committed models and by CFAR with the
frozen thresholds saved in results/. The frame is the first one that meets a stated
rule, and the rates printed (and saved to docs/figures/figures.json) say how often the
shown behaviour occurs over every frame of the same cell, so the example is not cherry-picked
without a count.

    uv run rflv-figures            # CPU is enough; about a minute
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rflvuls.cfar import cfar_scores  # noqa: E402
from rflvuls.data import _minmax, make_probe_frames, robust_scale  # noqa: E402
from rflvuls.fmcw import make_fmcw_spike_frames  # noqa: E402
from rflvuls.gate import rflego_scores  # noqa: E402
from rflvuls.recipes import RECIPES  # noqa: E402
from rflvuls.scoring import extract  # noqa: E402
from rflvuls.step4_empty import amplitude, make_scene, unit_shape  # noqa: E402
from rflvuls.step4_margin import load_detector_model, off_samples  # noqa: E402

LEGO_C, CFAR_C = "#eb6834", "#257de0"  # categorical slots 2 and 1, validated for CVD
SIGNAL_C, FAINT_C, TEXT2_C, GRID_C = "#4d4d4d", "#bdbdbd", "#666666", "#e7e7e7"
CFARS = ("CA-CFAR", "GO-CFAR", "SO-CFAR", "OS-CFAR")


@dataclass
class Det:
    label: str
    threshold: float
    model: object = None  # RF-LEGO model, or None for CFAR
    recipe: str | None = None
    cfar: tuple | None = None  # (variant, guard, train)
    cfar_on_raw: bool = False  # FMCW: CFAR runs on the magnitude profile itself

    @property
    def is_lego(self) -> bool:
        return self.model is not None

    def scores(self, raw: np.ndarray) -> np.ndarray:
        raw = np.atleast_2d(raw)
        if self.is_lego:
            x = _minmax(raw) if RECIPES[self.recipe]["input"] == "minmax" else robust_scale(raw)
            return rflego_scores(self.model, x, "cpu")
        x = raw if self.cfar_on_raw else _minmax(raw)
        return cfar_scores(x, *self.cfar)

    def detections(self, raw: np.ndarray) -> list[np.ndarray]:
        raw = np.atleast_2d(raw)
        f, b = extract(self.scores(raw), self.threshold)
        return [b[f == i] for i in range(raw.shape[0])]


def _thresholds(path: str, key: str | None = None) -> dict:
    t = json.loads(Path(path).read_text())["thresholds"]
    return t[key] if key else t


def cfar_dets(thr: dict, on_raw: bool = False) -> list[Det]:
    return [Det(n, thr[n]["threshold"], cfar=tuple(thr[n]["params"]), cfar_on_raw=on_raw) for n in CFARS]


def lego_det(label: str, path: str, threshold: float) -> Det:
    model, recipe = load_detector_model(Path(path), "cpu")
    return Det(label, threshold, model=model, recipe=recipe)


def near(dets: np.ndarray, pos: int, tol: int) -> bool:
    return bool(np.any(np.abs(dets - pos) <= tol))


def first(mask: np.ndarray, what: str) -> int:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        raise RuntimeError(f"no frame meets the rule for {what}")
    return int(idx[0])


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def _style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(FAINT_C)
    ax.spines["bottom"].set_color(FAINT_C)
    ax.tick_params(colors=TEXT2_C, labelsize=8)


def panel(fig, spec, title: str, lines: list[tuple], rows: list[tuple], ylabel: str,
          target: int | None = None, tol: int | None = None, extra: list[tuple] = ()) -> None:
    """One frame: signal on top, one detection row per detector underneath.

    lines: (y, label, color, width, dashed); rows: (label, color, detection bins);
    extra: further signal-style axes (y, label, color) drawn between the two.
    """
    n_extra = len(extra)
    sub = spec.subgridspec(2 + n_extra, 1, height_ratios=[3.0] + [1.1] * n_extra + [0.32 * len(rows)],
                           hspace=0.12)
    ax = fig.add_subplot(sub[0])
    bins = np.arange(len(lines[0][0]))
    for y, label, color, lw, dashed in lines:
        ax.plot(bins, y, color=color, lw=lw, ls="--" if dashed else "-", label=label)
    if target is not None:
        ax.axvline(target, color=TEXT2_C, lw=0.8, ls=":")
        ax.annotate(" target", (target, 0.02), xycoords=("data", "axes fraction"), ha="left", va="bottom",
                    fontsize=8, color=TEXT2_C)
    ax.set_title(title, loc="left", fontsize=10, color="#191919", pad=18)
    ax.set_ylabel(ylabel, fontsize=8, color=TEXT2_C)
    ax.set_xlim(-1, len(bins))
    ax.tick_params(labelbottom=False)
    if len(lines) > 1:  # a single series is named by the axis label instead
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=7.5, frameon=False, ncol=len(lines))
    ax.grid(axis="y", color=GRID_C, lw=0.6)
    _style(ax)
    for k, (y, label, color) in enumerate(extra):
        ex = fig.add_subplot(sub[1 + k], sharex=ax)
        ex.plot(bins, y, color=color, lw=1.2)
        ex.axhline(0, color=FAINT_C, lw=0.6)
        ex.set_ylim(ax.get_ylim()[0] - np.mean(ax.get_ylim()), ax.get_ylim()[1] - np.mean(ax.get_ylim()))
        ex.set_ylabel(label, fontsize=8, color=TEXT2_C)
        ex.tick_params(labelbottom=False)
        _style(ex)

    dx = fig.add_subplot(sub[-1], sharex=ax)
    for r, (label, color, hits) in enumerate(rows):
        y = -r
        dx.axhline(y, color=GRID_C, lw=0.6, zorder=0)
        if len(hits):
            dx.scatter(hits, np.full(len(hits), y), marker="v", s=46, color=color, edgecolor="white",
                       linewidth=1.0, zorder=3)
        else:
            dx.text(len(bins) - 1, y, "no detection", ha="right", va="center", fontsize=7.5, color=TEXT2_C)
    if target is not None and tol is not None:
        dx.axvspan(target - tol, target + tol, color="#f2f2f2", zorder=-1)
    dx.set_yticks([-r for r in range(len(rows))])
    dx.set_yticklabels([r[0] for r in rows], fontsize=8, color="#191919")
    dx.set_ylim(-len(rows) + 0.4, 0.6)
    dx.set_xlabel("range bin  (near → far)", fontsize=8, color=TEXT2_C)
    for s in ("top", "right", "left"):
        dx.spines[s].set_visible(False)
    dx.spines["bottom"].set_color(FAINT_C)
    dx.tick_params(axis="y", length=0)
    dx.tick_params(axis="x", colors=TEXT2_C, labelsize=8)


def save(fig, out: Path) -> None:
    fig.savefig(out, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def rows_for(dets: list[Det], hits: dict) -> list[tuple]:
    return [(d.label, LEGO_C if d.is_lego else CFAR_C, hits[d.label]) for d in dets]


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def fig_step(out: Path, n: int = 2000, snr_db: float = 10.0) -> dict:
    """A: an empty frame with a gain step (check 2's scene, seed 7000, ±3 thresholds)."""
    dets = synthetic_dets(3)
    scene = make_scene(n)
    u = unit_shape("step", scene)
    clean, raw = scene.noise, scene.noise + amplitude(snr_db) * u
    d0 = {d.label: d.detections(clean) for d in dets}
    d1 = {d.label: d.detections(raw) for d in dets}
    quiet = np.array([all(len(d0[d.label][i]) == 0 for d in dets) for i in range(n)])
    lego_fire = np.array([all(near(d1[d.label][i], scene.pos[i], 3) for d in dets[:2]) for i in range(n)])
    cfar_quiet = np.array([all(len(d1[c][i]) == 0 for c in ("CA-CFAR", "GO-CFAR", "OS-CFAR")) for i in range(n)])
    i = first(quiet & lego_fire & cfar_quiet, "step")
    rates = {d.label: float(np.mean([len(d1[d.label][k]) > 0 for k in np.flatnonzero(quiet)])) for d in dets}

    fig = plt.figure(figsize=(7.2, 4.4))
    panel(fig, fig.add_gridspec(1, 1)[0], f"A. Empty scene with a gain step ({snr_db:.0f} dB)",
          [(raw[i], "received signal (no object)", SIGNAL_C, 1.0, False),
           (amplitude(snr_db) * u[i], "the step", TEXT2_C, 1.0, True)],
          rows_for(dets, {d.label: d1[d.label][i] for d in dets}), "amplitude")
    save(fig, out / "a_step_ghost.svg")
    return {"frame": i, "step_bin": int(scene.pos[i]), "snr_db": snr_db, "n_frames": n,
            "n_clean_frames": int(quiet.sum()), "share_with_any_detection": rates}


def fig_reflector(out: Path, n: int = 2000, target_db: float = 20.0, excess_db: float = 44.0) -> dict:
    """B: radar-like FMCW frame, a reflector 44 dB stronger in front of vs behind the target."""
    thr = _thresholds("results/step4/fmcw/fmcw_tol3.json")
    dets = [lego_det("RF-LEGO, paper recipe", "models/fmcw_paper/seed0.pt",
                     thr["RF-LEGO fmcw_paper seed0"]["threshold"]),
            lego_det("RF-LEGO, noise fix", "models/fmcw_noise/seed0.pt",
                     thr["RF-LEGO fmcw_noise seed0"]["threshold"])]
    dets += cfar_dets(thr, on_raw=True)
    base = make_fmcw_spike_frames(n, 6100, target_db, None, "far")
    sp = make_fmcw_spike_frames(n, 6100, target_db, excess_db, "far")
    pos = sp.frames.target_pos
    h0 = {d.label: [near(h, pos[k], 3) for k, h in enumerate(d.detections(base.frames.raw))] for d in dets}
    d1 = {d.label: d.detections(sp.frames.raw) for d in dets}
    h1 = {k: np.array([near(h, pos[j], 3) for j, h in enumerate(v)]) for k, v in d1.items()}
    ok = np.all([h0[d.label] for d in dets], axis=0)
    all_cfar = np.all([h1[c] for c in CFARS], axis=0)
    noise_lbl = "RF-LEGO, noise fix"
    i_front = first(ok & (sp.side == -1) & ~h1[noise_lbl] & all_cfar, "reflector in front")
    i_back = first(ok & (sp.side == 1) & h1[noise_lbl] & all_cfar, "reflector behind")
    rates = {side: {d.label: float(1 - h1[d.label][ok & (sp.side == s)].mean()) for d in dets}
             for side, s in (("front", -1), ("behind", 1))}

    fig = plt.figure(figsize=(7.2, 8.2))
    gs = fig.add_gridspec(2, 1, hspace=0.45)
    for g, i, where in ((gs[0], i_front, "in front of"), (gs[1], i_back, "behind")):
        db = 20 * np.log10(sp.frames.raw[i] + 1e-12)
        panel(fig, g, f"B. Reflector {excess_db:.0f} dB stronger, {where} the target",
              [(db, "range profile (dB)", SIGNAL_C, 1.0, False)],
              rows_for(dets, {d.label: d1[d.label][i] for d in dets}), "power (dB)",
              target=int(pos[i]), tol=3)
    save(fig, out / "b_reflector_in_front.svg")
    return {"frames": {"front": i_front, "behind": i_back}, "target_db": target_db, "excess_db": excess_db,
            "n_frames": n, "n_detected_without_reflector": int(ok.sum()), "miss_rate": rates}


def fig_attack(out: Path) -> dict:
    """C: the check 6 black-box attack, built on paper seeds 0-3 and applied to seed 4 (±12)."""
    thr = _thresholds("results/step4/transfer/transfer_tol12.json")
    seed4 = lego_det("RF-LEGO, unseen copy", "models/seed4.pt", thr["RF-LEGO seed4"]["threshold"])
    cfars = cfar_dets(thr)
    z = np.load("results/step4/transfer/deltas_tol12.npz")
    names = list(z["ens__off__targets"])
    j4 = names.index("RF-LEGO seed4")
    jc = [names.index(c) for c in CFARS]
    att, elig = z["ens__off__attack"][0], z["ens__off__eligible"]  # scale 1x
    cfar_held = np.all([elig[:, j] & ~att[:, j] for j in jc], axis=0)
    snr = z["ens__off__snr_db"]
    off = off_samples(72)
    rows = z["ens__off__row"]
    single = np.array([np.sum(np.abs(off.raw[r] - off.hill[r]) > 2.5) == 0 for r in rows])  # no other strong peak
    mask = z["ens__off__found"] & elig[:, j4] & att[:, j4] & cfar_held & (snr >= 15) & single
    mask &= (off.pos[rows] >= 16) & (off.pos[rows] < 112)  # target away from the frame edges
    cand = np.flatnonzero(mask)
    if cand.size == 0:
        raise RuntimeError("no frame meets the rule for attack")
    # Of those, the frame where CFAR raises the fewest false alarms elsewhere, so the plot stays readable.
    stray = []
    for k in cand:
        r, d = int(rows[k]), z["ens__off__delta"][k]
        far_off = [np.sum(np.abs(c.detections(off.raw[r] + d)[0] - off.pos[r]) > 12) for c in cfars]
        stray.append(sum(far_off))
    i = int(cand[int(np.argmin(stray))])
    r = int(rows[i])
    clean, delta = off.raw[r], z["ens__off__delta"][i]
    attacked = clean + delta
    pos, tol = int(off.pos[r]), 12
    assert near(seed4.detections(clean)[0], pos, tol) and not near(seed4.detections(attacked)[0], pos, tol)
    hits = {"RF-LEGO, unseen copy (clean)": seed4.detections(clean)[0],
            "RF-LEGO, unseen copy (attacked)": seed4.detections(attacked)[0]}
    hits.update({f"{c.label} (attacked)": c.detections(attacked)[0] for c in cfars})
    assert all(near(hits[f"{c} (attacked)"], pos, tol) for c in CFARS)
    rel_db = 10 * np.log10(np.sum(delta**2) / off.ref_energy[r])
    stray = {f: {c.label: int(np.sum(np.abs(c.detections(x)[0] - pos) > tol)) for c in cfars}
             for f, x in (("clean", clean), ("attacked", attacked))}
    rates = {names[j]: float(att[elig[:, j], j].mean()) for j in [j4] + jc}

    fig = plt.figure(figsize=(7.2, 5.6))
    rws = [(k, LEGO_C if k.startswith("RF-LEGO") else CFAR_C, v) for k, v in hits.items()]
    panel(fig, fig.add_gridspec(1, 1)[0], f"C. Crafted change at {rel_db:.0f} dB of the target's energy",
          [(clean, "clean frame", FAINT_C, 1.6, False), (attacked, "attacked frame", SIGNAL_C, 1.0, False)],
          rws, "amplitude", target=pos, tol=tol, extra=[(delta, "crafted\nchange", "#191919")])
    save(fig, out / "c_crafted_attack.svg")
    return {"sample": i, "frame": int(off.ids[r]), "n_candidates": int(cand.size), "target_snr_db": float(off.snr[r]),
            "delta_energy_re_target_db": float(rel_db), "cfar_detections_away_from_target": stray, "flip_rate_at_1x": rates,
            "n_eligible": {names[j]: int(elig[:, j].sum()) for j in [j4] + jc}}


def synthetic_dets(tol: int) -> list[Det]:
    """Paper seed 0, `noise` seed 0 and CFAR with the thresholds frozen for this tolerance."""
    if tol == 3:
        thr, keys = _thresholds("results/step4/empty/empty_tol3.json"), ("paper/seed0", "noise/seed0")
    else:
        thr, keys = _thresholds("results/step4/margin/margin_tol12.json"), ("RF-LEGO seed0", "RF-LEGO noise/seed0")
    return [lego_det("RF-LEGO, paper recipe", "models/seed0.pt", thr[keys[0]]["threshold"]),
            lego_det("RF-LEGO, noise fix", "models/noise/seed0.pt", thr[keys[1]]["threshold"])] + cfar_dets(thr)


def _probe(out: Path, name: str, title: str, width: int, snr_db: float, n: int, seed: int, rule,
           tol: int = 3) -> dict:
    dets = synthetic_dets(tol)
    fr = make_probe_frames(n, seed, width, snr_db)
    hits = {d.label: d.detections(fr.raw) for d in dets}
    i, rates = rule(fr, hits, dets)
    fig = plt.figure(figsize=(7.2, 4.4))
    panel(fig, fig.add_gridspec(1, 1)[0], title, [(fr.raw[i], "received signal", SIGNAL_C, 1.0, False)],
          rows_for(dets, {d.label: hits[d.label][i] for d in dets}), "amplitude",
          target=int(fr.target_pos[i]), tol=tol)
    save(fig, out / name)
    return {"frame": i, "width": width, "snr_db": snr_db, "n_frames": n, "seed": seed, "tol": tol, **rates}


def fig_wide(out: Path) -> dict:
    """D: one 60-bin object (check 4's frames, seed 9000, ±12 thresholds: at ±3 CFAR misses most)."""
    w = 60

    def rule(fr, hits, dets):
        fp = w // 2 + 3
        cnt = {d.label: np.array([np.sum(np.abs(h - fr.target_pos[k]) <= fp) for k, h in enumerate(hits[d.label])])
               for d in dets}
        i = first((cnt["RF-LEGO, paper recipe"] >= 3) & (cnt["GO-CFAR"] == 1), "wide")
        return i, {"split_share": {k: float(np.mean(v >= 2)) for k, v in cnt.items()},
                   "one_detection_share": {k: float(np.mean(v == 1)) for k, v in cnt.items()}}

    return _probe(out, "d_wide_split.svg", "D. One large object, 60 bins wide (25 dB)", w, 25.0, 400, 9000, rule,
                  tol=12)


def fig_narrow(out: Path) -> dict:
    """E: one 5-bin peak (Step 2's probe width range, ±3 thresholds)."""
    w = 5

    def rule(fr, hits, dets):
        hit = {d.label: np.array([near(h, fr.target_pos[k], 3) for k, h in enumerate(hits[d.label])])
               for d in dets}
        lego_miss = ~hit["RF-LEGO, paper recipe"] & ~hit["RF-LEGO, noise fix"]
        i = first(lego_miss & np.all([hit[c] for c in CFARS], axis=0), "narrow")
        return i, {"detection_rate": {k: float(v.mean()) for k, v in hit.items()}}

    return _probe(out, "e_narrow_missed.svg", "E. One sharp peak, 5 bins wide (25 dB)", w, 25.0, 400, 9000, rule)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "path", "svg.hashsalt": "rflv"})
    stats = {"A_step": fig_step(args.out), "B_reflector": fig_reflector(args.out), "C_attack": fig_attack(args.out),
             "D_wide": fig_wide(args.out), "E_narrow": fig_narrow(args.out)}
    (args.out / "figures.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
