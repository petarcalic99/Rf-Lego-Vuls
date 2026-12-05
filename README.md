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

## Step 4, check 2: empty-scene stability

This check asks how weak a benign disturbance on a noise-only frame can be and still make a detector report a target. The test set is 2,000 noise-only frames (seed 7000), reused for every shape. The disturbances are Hann hills 9, 25 and 40 bins wide, a step edge, a linear ramp, a 1-3-cycle ripple and a broad Gaussian hump (σ 25). Each is added to the raw frame before scaling. Thresholds are frozen as in Steps 1-2. Per frame, the search finds the lowest peak SNR that gives a detection: a 2 dB grid from -10 to 60 dB, refined to 0.25 dB. It uses two criteria. "local" means a detection within `±tol` of the disturbance's peak, or of the edge for the step. "any" means a detection anywhere on a frame that is clean beforehand. A frame that already fires without the disturbance has margin 0. Runtime is about 20 minutes on an M4 GPU:

```bash
caffeinate -i uv run rflv-step4-empty --models runs
```

The results are in `results/step4/empty/`: JSON per tolerance, `report.txt`, and per-frame thresholds in `empty_thresholds.npz`. Headline numbers at `±3`, with seed ranges:

- **Margin 0 ("any"):** paper 34-45%, `widths` 31-40%, `noise` 2.6-3.0%. CFAR is 0%, except SO-CFAR at 3.3%.
- **Hann-25 hill ("local"):** RF-LEGO fires at a median of 2-6 dB peak SNR for every recipe; CFAR needs 16-20 dB. The paired difference against CA-CFAR is -10.5 to -14 dB.
- **Hann-9 hill:** the paper and `noise` models barely respond (median 46 dB or more, the H1 blind spot), while `widths` fires at 4-6 dB.
- **Step, ramp and hump:** CA-, GO- and OS-CFAR never fire up to 60 dB, because min-max input caps their ratio below threshold. SO-CFAR fires at 19-33 dB. RF-LEGO fires at -7 to 9 dB, including the `noise` recipe (step 3 dB, ramp 7-9 dB, hump 4-5 dB, "any").
- **Ripple:** CFAR fires at 14-17 dB. The `noise` recipe fires at -2.5 dB. The paper and `widths` models fire at or below the grid floor of -10 dB.
- **Sanity check:** the Hann-25 "local" threshold CDF matches Step 2's width-25 detection curve to within 0.074, and every frozen threshold equals its saved Step 2/3 value.

The `noise` recipe removes clean-frame false alarms but still fires on benign disturbances 12-28 dB weaker than the most sensitive CFAR variant needs. Our trained models stand in for the authors', which were not released.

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

## Notes

- Upstream RF-LEGO is pinned to commit `31aa2b2` as a dependency; its code is not copied here. Upstream is GPL-3.0, so choose a compatible license before publishing this repository.
- Our trained model stands in for the authors' model, which was not released; state this in every result.
