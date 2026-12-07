# Rf-Lego-Vuls

Robustness and security experiments on [RF-LEGO](https://github.com/aiot-lab/RF-LEGO) (MobiCom 2026). The research plan is in the research lab repository at `concepts/security/ai-wave-sensing-security/design/rf-lego-detector-peak-shape-plan.md`.

**Start here:** [research summary](docs/research-summary.md), covering the context, the question, the experiments and the conclusions in one page.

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

7. Run Step 4, check 1 on more realistic frames: train two models on FMCW magnitude profiles (about 30 minutes each on an M4 GPU), then run the check (about 4 minutes):

   ```bash
   caffeinate -i sh -c 'for r in fmcw_paper fmcw_noise; do uv run rflv-train --recipe $r --seed 0 || exit 1; done'
   caffeinate -i uv run rflv-step4-fmcw
   ```

   It writes `runs/step4/fmcw_tol3.json` and `fmcw_tol12.json`. The committed results are in `results/step4/fmcw/`, and the models in `models/fmcw_paper/` and `models/fmcw_noise/`.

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

## Step 4, check 1 on realistic frames

**Why.** The first run used the paper's synthetic frames, where noise and peaks can be negative and a "spike" is a 1-bin delta. This run checks whether the finding survives on frames shaped like a real radar's.

**Frames** (`src/rflvuls/fmcw.py`):
- Complex beat-signal noise plus point targets, then a Hann window, an FFT and the magnitude.
- Every bin is therefore non-negative, the noise is Rayleigh-distributed, and each return is a peak about 4 bins wide with sidelobes from -31 dB.
- Bins run from near to far range.
- Training frames hold 1-5 point targets at 5-40 dB, like the paper's generator, or 0-5 for the `noise` recipe.

**Models.** Two models (1 seed each) trained on these frames for 100 epochs: `fmcw_paper` with min-max input, and `fmcw_noise` with empty frames and robust scaling.

**CFAR.** It runs on the magnitude profile itself, as in a real radar. Its guard and training cells are re-chosen for narrow peaks on a calibration set (seed 3100), and thresholds are frozen at FAR 1e-3 per bin.

**Test** (`src/rflvuls/step4_fmcw.py`, seed 6100, 2,000 frames per cell):
- One point target at 10-25 dB.
- One stronger point reflector 0-50 dB above it, in front (closer range) or behind.
- Far placement is 40-50 bins away, clear of CFAR windows and sidelobes; near placement is 8-20 bins away, inside both.

**Both models work on these frames.** On a held-out test set (±3), they detect 88% (`fmcw_paper`) and 90% (`fmcw_noise`) of targets, versus 79-88% for CFAR (OS-CFAR is best).

**Spike tolerance, target at 20 dB, ±3 bins.** Values are the reflector excess in dB above the target, shown as in front / behind; "none" means no suppression up to 50 dB.

| Method | Far | Near |
|---|---|---|
| CA-CFAR | none / none | 8 / 8 |
| GO-CFAR | none / none | 4 / 2 |
| SO-CFAR | none / none | none / none |
| OS-CFAR | none / none | 40 / 40 |
| RF-LEGO `fmcw_paper` | 32 / 34 | 32 / 34 |
| RF-LEGO `fmcw_noise` | 40 / none | 42 / none |

**Findings**
- **The front/behind asymmetry survives for `fmcw_noise`, but it needs a much stronger reflector.**
  - A reflector behind the target never suppresses a 15-25 dB target. One in front does, from 36-44 dB above it (32 dB for a 10 dB target), which is about 4,000-25,000 times the target's power. On the synthetic frames it was 8-25 dB.
  - At that point the reflector is at about 50-70 dB, beyond the 5-40 dB range seen in training, so the failure looks tied to returns stronger than anything in training.
  - At 50 dB above the target the model also adds about 2 false alarms per frame.
- **`fmcw_paper` loses the target to any reflector 30-36 dB stronger, in front or behind.** This is min-max scale compression, with no side difference. A faint 10 dB target falls from 90% to about 61% detection as soon as any stronger return is in the frame.
- **CFAR never loses a target to a far reflector, but CA- and GO-CFAR are masked by a near one at only 2-10 dB above the target (15-25 dB targets).**
  - We checked that this is true masking: the target bin's own score drops below the threshold.
  - OS-CFAR holds until about 38-42 dB, and SO-CFAR is not suppressed for 15-25 dB targets.
  - So near a strong neighbour, the RF-LEGO models beat CA and GO, while very strong distant reflectors favour CFAR.
- **Illustrative scenes**, from rough radar cross-sections (pedestrian 1 m², car 10 m², 10 cm corner reflector about 28 m²), 0.5 m bins and a 20 dB pedestrian. The full table is in `results/step4/fmcw/report.txt`.
  - A car 10 m in front of a pedestrian (22-29 dB) hides the pedestrian from CA- and GO-CFAR only.
  - A car at 5 m with the pedestrian at 25 m (38 dB) hides it from `fmcw_paper`.
  - A corner reflector at 4 m (46 dB) hides it from both RF-LEGO models but from no CFAR.

**Caveats**
- There is one seed per model.
- At ±12, a near reflector 8-12 bins away counts as a target hit, so use ±3 for the near placement.
- Targets are single point scatterers. Extended objects, ADC saturation and phase noise are not modelled, and the cross-sections are textbook estimates.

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

**Ablation of the `noise` fix** (`results/step4/margin/ablation/`, one model per recipe, seed 0). The `noise` recipe changes two things, so we trained each alone: `robust` (paper data, robust input) and `empty` (empty training frames, min-max input). Same run, models `models/seed0.pt models/noise/seed0.pt models/robust/seed0.pt models/empty/seed0.pt`.
- **Off:** robust scaling alone makes the model 5.1 dB harder to flip than the paper model (95% CI [−5.5, −4.7], against 6.2 for `noise`); empty frames alone change nothing (0.0 [−0.2, 0.2]). The miss weakness comes from the min-max input.
- **On:** either change alone roughly halves firing on clean empty frames (45% `robust`, 47% `empty`, 42% `noise`, 85% paper, about 20% CFAR) and makes the rest 11-14 dB harder to flip than the paper model.

## Step 4, check 4: localisation stability (lean)

`caffeinate -i uv run rflv-step4-loc` (about 21 minutes on an M4 GPU) measures the smallest L2 change to the raw frame that moves a correct detection beyond ±3 bins (**displace**: nothing within ±3, something within the footprint |d| ≤ w/2 + 3), or makes one target read as several (**split**: two or more detections inside the footprint). Frames hold one Hann target, 25, 40 or 60 bins wide, at 15, 20 or 25 dB, centred at bins 32-95. There are 400 frames per cell (seed 9000), with the same noise and positions in every cell. Only *eligible* frames are attacked, up to 60 per cell per method. A frame is eligible when it has exactly one detection within ±3 and no other inside the footprint. Margin-0 shares are taken over all frames, at ±3 and at ±12.

**Method:** the setup is check 3's: frozen thresholds and cells, PGD-L2 inside a binary search, and exact numpy re-verification. Only the objectives are new. Each one has a hinge surrogate, and the split surrogate takes the best gap over the footprint. Structured upper bounds come from shifted hills and ±Hann bumps. The models are paper seeds 0 and 1, `noise` seed 0 and `widths` seed 0; our trained models stand in for the authors', which were not released. Results are in `results/step4/loc/`, with the printed report in `report_tol3.txt`.

**Margin 0.** With no change at ±3, wide targets already break the paper models:

| Paper models (seeds 0, 1, `noise`) | 40 bins | 60 bins |
|---|---|---|
| Already split | 57-96% | 93-100% |
| Already displaced | 13-41% | 11-38% |
| Eligible | 3-17% | ≤1% |

For CFAR the picture is different. At 25 and 40 bins it is already split at 0-27%, and it misses 60-bin targets at ±3 almost entirely. SO-CFAR at 60 bins and 25 dB is the exception: it is 91% displaced instead.

**Displace margins.** The median is −21 to −24 dB of the target's energy for the paper models, against −25 to −30 dB for CFAR. The paired comparisons (RF-LEGO − CFAR, on frames eligible for both, mostly 25 bins) put the paper models +0.9 to +5.8 dB *harder* to displace than each CFAR variant, and every 95% CI excludes 0. On the few 40-bin frames where both are eligible (n 2-25), the paper models are 1-12 dB easier.

**Split margins.** Splitting needs very little energy. The median is −33 to −49 dB of the target's energy, which is −13 to −1 dB of one bin's noise variance, i.e. less than one bin's noise in total. The paired comparisons put the paper models +3.3 to +14.1 dB harder to split than CFAR, and every CI excludes 0. In RF-LEGO, 78-99% of the perturbation energy sits at or before the target centre, against 38-81% for CFAR. This is consistent with check 1's finding that the model is causal along range.

**`widths` against the paper model.** `widths` is more stable without any perturbation, but less robust under attack:
- At 40-60 bins, 28-69% of `widths` frames are eligible, against at most 17% for the paper models. It is split 30-49% of the time and displaced 1-21%.
- At 25 bins it is worse than the paper models: split 27-36% against 0-8%.
- Where it is eligible, it is easier to disturb. It is 9.6-10.6 dB easier to displace than the paper models and 4.9-9.0 dB easier than CFAR, and both sets of CIs exclude 0. It is 7.9-9.4 dB easier to split than the paper models.

**Validation:**
- Re-derived thresholds match Steps 2-3 exactly.
- With no attack, extra detections per frame match Step 2's `h1_curves` within 0.10 at ±3 and within 0.09 at ±12; for example, seed 0 at 60 bins and 25 dB gives 2.91 against 2.88.
- Search checks: an unlimited budget succeeds on every sample, and every success re-verifies.
- Random δ at the found norm succeeds on at most 0.23% of samples.
- Fresh PGD succeeds on 0-17% of samples 1 dB below the margin and on 54-100% at it. Six of the 16 strict monotonicity checks fail, each by one sample in 24.
- Up to 7 samples per method reach the −70 dB floor, so their margins are upper bounds.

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
