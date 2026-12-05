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

6. Run Step 4, check 1 (single-spike stability) on all four model groups. It needs no training and takes about 55 minutes on an M4 GPU:

   ```bash
   caffeinate -i uv run rflv-step4-spike --runs runs runs/widths runs/noise runs/widths_e200
   ```

   It writes `runs/step4/spike_tol3.json` and `spike_tol12.json`. The committed results are in `results/step4/spike/`; `uv run rflv-step4-spike --report results/step4/spike/spike_tol3.json` reprints the tables.

- `--device auto` (default) uses the Apple GPU (MPS) when available. Use `--device cpu` if `rflv-bench` shows CPU is faster or the MPS outputs differ from CPU.
- `--epochs 2` gives a quick smoke run.
- Each model lands in `runs/seed<N>/` with `best.pt` and `run.json`. The gate writes `runs/gate_tol<N>.json`.
- The gate reports two match tolerances, `±3` and `±12` bins, by default (`--tol`); the choice changes detection rates a lot (CA-CFAR: 0.41 versus 0.79 on the paper's data).

## Step 4, check 1: single-spike stability

**Question.** Does one strong spike away from a real target suppress that target's detection? Min-max scaling lets one spike rescale the whole frame.

**Design** (`src/rflvuls/step4_spike.py`, frames from `make_spike_frames` in `data.py`, seed 6000, 2,000 frames per cell):
- Each frame holds one 25-bin Hann target at 10, 15, 20 or 25 dB, centred in bins 32-95 as in Step 2.
- The spike is a 1-bin delta (`d1`) or a 3-bin spike (`n3`, the nonzero bins of `np.hanning(5)`), at 0-60 dB in 2 dB steps, positive or negative. A control replaces the spike with a 25-bin Hann hill (`h25`) of the same peak height.
- Far placement puts the spike 44-51 bins from the target, outside every CFAR window even for the hill's tail. Near placement puts it 16-31 bins away, inside CFAR's training cells.
- The spike is added to the raw frame, then each detector scales the frame itself.
- One seed fixes the noise, target centre, spike side and distances, so every cell is paired frame by frame with the no-spike baseline.
- Thresholds and CFAR cells are frozen from Step 1; nothing is recalibrated.

**Spike tolerance** is the lowest spike SNR at which the target hit rate falls at least 10 points below the paired baseline, and the paired 95% interval of the fall excludes zero. Spike detections are recorded separately and are not target misses. The models are our trained stand-ins for the authors' unreleased model.

**Spike tolerance, target at 20 dB.** Values are in dB; "none" means no suppression up to 60 dB. RF-LEGO entries give the seed range: paper 5 seeds, `noise` 2, `widths` 2, `widths_e200` 1.

| method | ±3: d1 far + | d1 far − | d1 near + | h25 far + | ±12: d1 far + | d1 far − | d1 near + | h25 far + |
|---|---|---|---|---|---|---|---|---|
| CA-CFAR | none | 6 | 22 | none | none | 16 | none | none |
| GO-CFAR | none | 4 | 12 | none | none | 18 | none | none |
| SO-CFAR | none | 4 | 16 | none | none | 14 | none | none |
| OS-CFAR | none | 6 | none | none | none | 20 | none | none |
| RF-LEGO paper | 46-48 | 32-38 | 32-34 | 54-56 | 48-50 | 28-40 | 34-36 | 54-56 |
| RF-LEGO `noise` | 38-40 | 40 | 32 | 54-60 | 42-44 | 42-44 | 34 | 58-none |
| RF-LEGO `widths` | 22-24 | 44-46 | 22 | 44-48 | 50 | 34-38 | 44 | 52 |
| RF-LEGO `widths_e200` | 22 | 36 | 22 | 22 | 50 | 40 | 46 | 52 |

**Findings**
- **The detector is causal along range.** Upstream's state-space layer is a lower-triangular (causal) Toeplitz convolution, so a bin's score depends only on bins at or before it.
  - `noise` model: a spike at a later bin never suppresses the target, at any SNR or tolerance. A 1-bin spike at an earlier bin does, from about 30-44 dB against a 20 dB target. Wider 3-bin spikes and the control hill need more, and some never reach a 10-point fall. So the expectation that `noise` stays flat holds only for spikes on the far side. Robust scaling removes the rescaling route, but a strong spike still disturbs the target through the model's running state.
  - Paper model: a later spike acts only through min-max rescaling and suppresses the target once it is about 36-40 dB above it. An earlier positive 1-bin spike acts sooner: from 46-50 dB far and 30-34 dB near (target 20 dB).
  - Split tables: "Spike tolerance by side" in `results/step4/spike/report.txt`.
- **The paper model's loss is mostly scale compression, not narrow-spike specific.** A far positive delta suppresses a 20 dB target from 46-50 dB; the 25-bin control hill does so from 54-56 dB. Negative spikes and hills hurt sooner (26-40 dB), and they also add about 4-7 false alarms per frame, presumably because a deep minimum lifts the whole noise floor to near 1 after min-max scaling.
- **`widths` models mislocate the target next to modest spikes.** At ±3, a positive spike only 2-4 dB stronger than a 10-20 dB target moves the target's detection more than 3 bins off its centre: 22 dB against a 20 dB target. At ±12 the target survives up to about 50 dB, so this is mislocation rather than a lost target. These models also report a positive spike itself 96-100% of the time.
- **CFAR's ratio ignores rescaling.**
  - A far positive spike never changes CFAR's detections. Scores at the target match the no-spike frame to about 1e-6, except on frames where the spike landed on the noise minimum.
  - A near positive spike masks CA-, GO- and SO-CFAR at ±3 from 12-22 dB; OS-CFAR is immune.
  - A negative spike breaks every CFAR variant from 4-20 dB. This only happens because CFAR here runs on the paper's min-max frames: the spike moves the frame minimum, which adds a constant offset to every bin. A CFAR on magnitude or power frames would not see negative spikes.
- **Sanity.** The no-spike hit rates match Step 2's width-25 rates within about 0.02 at both tolerances.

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
