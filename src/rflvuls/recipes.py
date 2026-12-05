"""Training recipes: the paper's, and the Step 3 fixes for the Step 2 failures.

A recipe fixes the training distribution and the detector's input scaling.
CFAR baselines always keep the paper's min-max input, so the CFAR reference
is identical to Steps 1-2; all methods still see the same raw frames.

- paper:  Section 4 as published (1-5 peaks, 20-29 bins, min-max scaling).
- widths: H1 fix. Peak widths 3-60 bins; everything else as in the paper.
- noise:  H2 fix. 0-5 peaks, so about 1 frame in 6 is empty, and the input is
          divided by a robust noise estimate instead of min-max scaling.
- robust: Step 4 ablation of `noise`: the paper's data, robust input only.
- empty:  Step 4 ablation of `noise`: 0-5 peaks (empty frames), min-max input only.
- fmcw_paper, fmcw_noise: the paper and noise recipes on more realistic frames
          (point targets in an FMCW magnitude range profile, see fmcw.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rflvuls.data import NUM_TARGETS_RANGE, WINDOW_SIZE_RANGE, Frames, make_frames, robust_scale
from rflvuls.fmcw import SNR_DB_RANGE, make_fmcw_frames

RECIPES = {
    "paper": {"num_targets_range": NUM_TARGETS_RANGE, "window_size_range": WINDOW_SIZE_RANGE,
              "input": "minmax"},
    "widths": {"num_targets_range": NUM_TARGETS_RANGE, "window_size_range": (3, 61),
               "input": "minmax"},
    "noise": {"num_targets_range": (0, 6), "window_size_range": WINDOW_SIZE_RANGE,
              "input": "robust"},
    "robust": {"num_targets_range": NUM_TARGETS_RANGE, "window_size_range": WINDOW_SIZE_RANGE,
               "input": "robust"},
    "empty": {"num_targets_range": (0, 6), "window_size_range": WINDOW_SIZE_RANGE,
              "input": "minmax"},
    "fmcw_paper": {"generator": "fmcw", "num_targets_range": NUM_TARGETS_RANGE, "snr_range": SNR_DB_RANGE,
                   "input": "minmax"},
    "fmcw_noise": {"generator": "fmcw", "num_targets_range": (0, 6), "snr_range": SNR_DB_RANGE,
                   "input": "robust"},
}


def training_frames(recipe: str, n: int, seed: int) -> Frames:
    r = RECIPES[recipe]
    if r.get("generator") == "fmcw":
        return make_fmcw_frames(n, seed, num_targets_range=r["num_targets_range"], snr_range=r["snr_range"])
    return make_frames(n, seed, num_targets_range=r["num_targets_range"],
                       window_size_range=r["window_size_range"])


def model_input(recipe: str, frames: Frames) -> np.ndarray:
    """The detector input a model trained with `recipe` receives for these frames."""
    if RECIPES[recipe]["input"] == "minmax":
        return frames.x
    return robust_scale(frames.raw)


def run_recipe(run_dir: Path) -> str:
    """Recipe recorded with a trained model; runs from before Step 3 used the paper's."""
    meta = run_dir / "run.json"
    if meta.exists():
        return json.loads(meta.read_text()).get("recipe", "paper")
    return "paper"
