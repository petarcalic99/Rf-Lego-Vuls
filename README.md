# Rf-Lego-Vuls

Robustness and security experiments on [RF-LEGO](https://github.com/aiot-lab/RF-LEGO) (MobiCom 2026). The research plan is in the research lab repository at `concepts/security/ai-wave-sensing-security/design/rf-lego-detector-peak-shape-plan.md`.

## Current step: reproduction gate (Step 1)

Before testing any weakness, we check that our own trained copy of the RF-LEGO Detector behaves like the paper's: it must detect more targets than classical CA-CFAR at the same false-alarm rate on the paper's synthetic data.

- **Model:** upstream `DetectorModel`, 2 layers, about 0.4M parameters, trained with the upstream `BaseTrainer` and the paper's settings (30k frames, 80/20 split, AdamW, learning rate 1e-3, batch 512, dropout 0.2). Epochs are not stated in the paper; 100 follows the upstream README.
- **Data:** an exact, seeded copy of upstream `generate_sequence` (paper §4), verified frame by frame in `tests/`.
- **Baselines:** CA-, GO-, SO- and OS-CFAR on the same min-max-scaled frames. Guard and training cells are chosen on a calibration set, then frozen.
- **Scoring:** one rule for every method (`src/rflvuls/scoring.py`). Adjacent bins above the threshold form one detection at their highest score. A target counts as found if a detection lies within `±tol` bins of it.

## Setup (macOS on Apple silicon, or Linux)

Requires [uv](https://docs.astral.sh/uv/) (`brew install uv`).

```bash
git clone https://github.com/petarcalic99/Rf-Lego-Vuls.git
cd Rf-Lego-Vuls
git checkout claude/focused-keller-d6dmcm
uv sync --extra dev
uv run pytest -q
```

## Run

Run each step separately; do not paste them as one block.

1. Measure speed per device and check that the GPU agrees with the CPU (about one minute):

   ```bash
   uv run rflv-bench
   ```

2. Train five models on the faster device from step 1 (`mps` or `cpu`). `caffeinate -i` keeps the Mac awake:

   ```bash
   caffeinate -i uv run rflv-train --seed 0 --device mps
   for s in 1 2 3 4; do caffeinate -i uv run rflv-train --seed $s --device mps; done
   ```

3. Run the reproduction gate on all trained seeds:

   ```bash
   uv run rflv-gate
   ```

4. Run Step 2, the peak-width (H1) and empty-frame (H2) tests, on the trained seeds. It needs no training and takes about 15 minutes on an M4 GPU:

   ```bash
   caffeinate -i uv run rflv-step2
   ```

   It prints both tests per tolerance and writes `runs/step2_tol3.json` and `runs/step2_tol12.json`. The committed results are in `results/step2/`; `uv run rflv-step2-report` prints the verdict tables (SNR losses, extra detections, empty-frame ratios with 95% intervals) from them.

5. Run Step 3: retrain with each fix, then rerun the gate and Step 2 on the new models. Training takes about 5 hours for 10 models on an M4 GPU:

   ```bash
   caffeinate -i sh -c 'for r in widths noise; do
     for s in 0 1 2 3 4; do uv run rflv-train --recipe $r --seed $s || exit 1; done
     uv run rflv-gate --runs runs/$r && uv run rflv-step2 --runs runs/$r || exit 1
   done'
   ```

   Each recipe writes its models and results to `runs/<recipe>/`: `widths` trains on peaks 3-60 bins wide (H1 fix), and `noise` adds empty frames and divides by a robust noise estimate (H2 fix). See `src/rflvuls/recipes.py`. CFAR keeps the paper's input, so its numbers match Steps 1-2. Afterwards, `uv run rflv-step2-report --results runs/widths` (or `runs/noise`) prints the verdict tables.

- `--device auto` (default) uses the Apple GPU (MPS) when available. Use `--device cpu` if `rflv-bench` shows CPU is faster or the MPS outputs differ from CPU.
- `--epochs 2` gives a quick smoke run.
- Each model lands in `runs/seed<N>/` with `best.pt` and `run.json`. The gate writes `runs/gate_tol<N>.json`.
- The gate reports two match tolerances, `±3` and `±12` bins, by default (`--tol`); the choice changes detection rates a lot (CA-CFAR: 0.41 versus 0.79 on the paper's data).

## Step 4, check 3: minimum-perturbation margin (lean)

`caffeinate -i uv run rflv-step4-margin` (about 26 minutes on an M4 GPU) measures how small an L2 change to the raw frame, made before any scaling, flips each detector's output on identical frames. CFAR sees the min-max frame, and each RF-LEGO model sees its recipe's input. Thresholds and CFAR cells are frozen as in Steps 1-2, at ±12 bins.
- **Off** (504 targets, `make_frames(seed=8000)`, 72 per 5-dB SNR band): make a detected target undetected.
- **On** (`make_empty_frames(seed=8100)`, up to 2,000 frames): create any detection on an empty frame.

**Method:** a differentiable copy of each pipeline (`step4_torch.py`) drives PGD-L2 (100 steps, 3 restarts) inside a binary search on the budget (9 steps). Structured perturbations (hill cancellation, energy on CFAR training cells, a 25-bin Hann hill) give an upper bound. Only flips re-verified with the exact numpy scoring rule count.

**Models:** paper seeds 0 and 1, and `noise` seed 0. Our trained models stand in for the authors', which were not released.

Results are in `results/step4/margin/`, with the printed report in `report_tol12.txt`.

**Off.** On the 363 targets every method detects, the paper models flip with a median of −19.8 and −19.9 dB of the target's energy, against −13 to −18 dB for CFAR. That makes them 4-8 dB easier to flip than each CFAR variant; for example, seed 0 against CA-CFAR is −4.9 dB, 95% CI [−5.5, −3.3]. The gap comes from targets of 20 dB and above, where it reaches −8 to −14 dB at 30-40 dB. At 10-20 dB the paper models are as hard to flip as CFAR or slightly harder. The `noise` model is about 6-7 dB harder to flip than the paper models and on par with CFAR.

**On.** Without any perturbation, the paper models already fire on 85-87% of empty frames, against 17-24% for CFAR and 42% for `noise`. On the remaining frames their median margin is −15 to −16 dB of one bin's noise variance, against −5 to −10 dB for CFAR. On the 49 frames clean for every method, that makes them 1-8 dB easier to flip; the confidence intervals for GO- and OS-CFAR include 0.

**Search checks:**
- An unlimited budget flips every sample.
- Fresh PGD succeeds at 0-4% of samples 1 dB below the found margin and at 87-99% at the margin, rising monotonically with budget.
- Random δ at the found norm flips at most 0.5% of samples.
- A gradient-free random search (500 queries) beats the gradient result by more than 0.5 dB on at most 3% of a 100-sample subset.

## Step 4, check 5: do the Step 3 fixes improve robustness?

`uv run rflv-step4-fixes` builds the verdict tables. It reads checks 1 and 2 from their saved results (copied to `results/step4/fixes/inputs/`) and check 3 from a new run on the fix models. To redo that run (46 minutes on an M4 GPU), use `caffeinate -i uv run rflv-step4-fixes margin --models models/seed0.pt models/seed1.pt models/noise/seed0.pt models/noise/seed1.pt models/widths/seed0.pt models/widths/seed1.pt models/widths_e200/seed0.pt --methods RF-LEGO --out results/step4/fixes/margin_fixes_tol12.json`. It is `rflv-step4-margin` with the same settings and frames, and it also saves per-frame clean and attacked flags.

**Rule.** A fix improves (or worsens) robustness only if both hold:
- The 95% bootstrap CI of the median paired fix − paper margin difference excludes 0.
- The effect is larger than the largest median difference between two paper seeds.

The rule is applied per check, direction and tolerance. Check 1 saved only per-cell curves, so it is compared at the seed level over cells (spike type × placement × target SNR 15-25 dB). `widths` and `noise` have 2 seeds each, so verdicts are weak. `widths_e200` is a one-seed side row. Our trained models stand in for the authors'.

Results are in `results/step4/fixes/` (`report.txt`, `verdicts.json`, `margin_fixes_tol12.json`).
- **`noise` improves:**
  - Check 3 off: +5.8 dB [5.7, 6.4].
  - Check 3 on: +8.0 dB on frames clean for all models. It fires on 43 points fewer empty frames (43% versus 85%).
  - Check 2: 38-41 points fewer margin-0 frames.
  - Check 1: negative spikes at ±12, +16 dB.
- **`noise`, no clear difference:** check 1 positive spikes, and check 2's local threshold at ±12.
- **`widths` worsens:**
  - Check 3 off: −2.6 dB [−3.0, −2.3].
  - Check 3 on: it fires on 95-97% of empty frames.
  - Check 2 local: −5.5 dB at ±12.
  - Check 1: positive spikes at ±3, −11.6 dB.
- **`widths` improves** on negative spikes at ±3 (+9.8 dB).
- **`widths_e200`** behaves like `widths`, so more epochs do not change this.

Against the saved CFAR margins, `noise` is on par with CFAR in check 3, or up to 4 dB harder to flip. PR #5's one-seed ablation suggests the robust input scaling, not the empty training frames, does the work.

## Notes

- Upstream RF-LEGO is pinned to commit `31aa2b2` as a dependency; its code is not copied here. Upstream is GPL-3.0, so choose a compatible license before publishing this repository.
- Our trained model stands in for the authors' model, which was not released; state this in every result.
