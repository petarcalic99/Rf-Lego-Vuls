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

## Step 4, check 6: cross-seed transfer (lean)

`caffeinate -i uv run rflv-step4-transfer` (about 18 minutes on an M4 GPU) asks whether a minimal perturbation found on one trained copy also flips another copy.
- **Sources:** check 3's search, re-run on paper seeds 0 and 1 with the same frames and settings, now keeping every verified δ (`deltas_tol12.npz`). The regenerated medians match check 3 within 0.06 dB.
- **Black-box source:** the same search on an ensemble of paper seeds 0-3, off only (summed per-model hinge losses; all four flips verified), on 252 targets (36 per SNR band). It is then tested on held-out seed 4.
- **Transfer:** each δ at 1×, 1.5×, 2× and 4× goes to every other model and CFAR variant (exact numpy rule, ±12, frozen thresholds). It is scored only where the target passes the clean precondition (off: target detected; on: frame clean).
- **Controls:** a Gaussian δ of the same norm and a bin-shuffled δ, 4 draws each. We report attack − max(control), with a bootstrap 95% CI.

Our trained models stand in for the authors', which were not released. Results are in `results/step4/transfer/`.

**Off** (attack rate on other paper seeds; both controls ≤ 1%):
- At 1×: seed 0 → 8%, seed 1 → 6%.
- At 2×: 32-36%.
- Held-out black box: the ensemble's δ flip seed 4 on 25% of targets at 1× and 47-51% at 1.5-2×, CI [+0.20, +0.30] at 1×.
- `widths` models flip at 7-23%. `noise` models flip at 1-2% up to 2× and 13-20% only at 4×.
- CFAR flips less often than under the shuffled control at every scale, so nothing transfers to CFAR.
- Transfer is highest for targets below 20 dB.

**On:** δ from paper seeds make other paper seeds fire on 38-47% of their clean empty frames at 1× and 69-73% at 2×, and `widths` on 33-47%. `noise` fires on 2% and CFAR on under 1%.

The sensitivity is recipe-wide: it carries between paper seeds and partly to `widths` (also min-max input). The robust-scaled `noise` recipe and CFAR do not share it.

Scaling an off δ up does not always keep the source flipped (68% at 1.5×). A larger δ can create a new detection within ±12 of the target, which then counts as a hit.

## Notes

- Upstream RF-LEGO is pinned to commit `31aa2b2` as a dependency; its code is not copied here. Upstream is GPL-3.0, so choose a compatible license before publishing this repository.
- Our trained model stands in for the authors' model, which was not released; state this in every result.
