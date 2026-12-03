"""Summarise saved Step 2 results: verdict tables for H1 and H2.

Reads results/step2/step2_tol{3,12}.json (written by rflv-step2) and prints:
- H1: SNR loss (dB) at 90% and 50% detection per width, CFAR versus the
  RF-LEGO seed range ("never" if any seed never reaches the level), and extra detections per single-target frame at 25 dB.
- H2: share of empty frames with a false alarm, and the RF-LEGO / CFAR
  ratio with a 95% log-scale (Katz) interval. When a CFAR variant has zero
  false alarms, a lower bound from the Wilson intervals is printed instead.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _f(v: float | None) -> str:
    return "  never" if v is None else f"{v:7.1f}"


def report(d: dict) -> None:
    tol, widths = d["tol"], [str(w) for w in d["widths"]]
    names = list(d["h2"])
    lego = [n for n in names if n.startswith("RF-LEGO")]
    cfar = [n for n in names if n not in lego]
    print(f"\n===== ±{tol} bins =====")
    for mode in ("peak", "energy"):
        for key in ("loss90_db", "loss50_db"):
            print(f"\nH1 {mode}-matched {key} by width " + " ".join(f"{w:>7s}" for w in widths))
            for n in cfar:
                print(f"  {n:18s}" + " ".join(_f(d["h1_summary"][n][mode][w][key]) for w in widths))
            for agg in ("min", "max"):
                row = []
                for w in widths:
                    xs = [d["h1_summary"][n][mode][w][key] for n in lego]
                    row.append(None if any(x is None for x in xs) else getattr(np, agg)(xs))
                print(f"  {'RF-LEGO ' + agg:18s}" + " ".join(_f(v) for v in row))
    i = int(np.argmin(np.abs(np.array(d["snr_db"]) - 25)))
    print(f"\nH1 peak-matched, {d['snr_db'][i]:g} dB: detection rate / extra detections per frame")
    for n in cfar + lego:
        c = d["h1_curves"][n]["peak"]
        print(f"  {n:18s}" + " ".join(f"{c[w]['dr'][i]:.2f}/{c[w]['far'][i] * 128:.2f}" for w in widths))

    n_frames = d["n_empty"]
    print("\nH2: share of empty frames with a false alarm; RF-LEGO / CFAR ratio [95% CI]")
    for c in cfar:
        kc = round(d["h2"][c]["frames_with_false_alarm"] * n_frames)
        cells = []
        for n in lego:
            kl = round(d["h2"][n]["frames_with_false_alarm"] * n_frames)
            if kc == 0:
                cells.append(f">={d['h2'][n]['frames_ci95'][0] / d['h2'][c]['frames_ci95'][1]:.0f}")
            else:
                r = kl / kc
                se = np.sqrt(1 / kl - 1 / n_frames + 1 / kc - 1 / n_frames)
                cells.append(f"{r:.1f} [{r * np.exp(-1.96 * se):.1f}, {r * np.exp(1.96 * se):.1f}]")
        print(f"  vs {c:9s} ({kc / n_frames:.3f}): " + "; ".join(cells))
    print("  RF-LEGO shares: " + ", ".join(f"{d['h2'][n]['frames_with_false_alarm']:.3f}" for n in lego))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=Path("results/step2"))
    args = ap.parse_args()
    for p in sorted(args.results.glob("step2_tol*.json"), key=lambda p: int(p.stem[9:])):
        report(json.loads(p.read_text()))


if __name__ == "__main__":
    main()
