# Experiments and evidence

This page backs up the [research summary](research-summary.md). It goes through every experiment in order: the question, how it was measured, the data and what the data show. Each section ends with its raw result files, which hold every number quoted here. The full lab notes are in the personal Research Lab, under `concepts/security/ai-wave-sensing-security/`.

At the end, a table maps every claim of the summary to the section that supports it.

## Contents

- [Common setup](#common-setup)
- [Step 1: does our copy reproduce the paper?](#step-1-does-our-copy-reproduce-the-paper)
- [Step 2: outside the training data](#step-2-outside-the-training-data)
- [Step 2b: did we omit something the paper specifies?](#step-2b-did-we-omit-something-the-paper-specifies)
- [Step 3: can retraining fix it?](#step-3-can-retraining-fix-it)
- [Step 4, check 1: a strong return in front of the target](#step-4-check-1-a-strong-return-in-front-of-the-target)
- [Step 4, check 2: ghosts from background structure](#step-4-check-2-ghosts-from-background-structure)
- [Step 4, check 3: the cheapest attack, with the weights](#step-4-check-3-the-cheapest-attack-with-the-weights)
- [Step 4, check 4: moving or splitting a target](#step-4-check-4-moving-or-splitting-a-target)
- [Step 4, check 5: do the fixes make it more robust?](#step-4-check-5-do-the-fixes-make-it-more-robust)
- [Step 4, check 6: the attack without the weights](#step-4-check-6-the-attack-without-the-weights)
- [What the paper claims and tests](#what-the-paper-claims-and-tests)
- [From summary claims to evidence](#from-summary-claims-to-evidence)
- [Reproducing](#reproducing)

## Common setup

These choices hold for every step unless a section says otherwise.

- **Models.** The authors released no weights, so every RF-LEGO model here is our own copy, trained from upstream code (commit `31aa2b2`) with the paper's settings: the upstream `DetectorModel` (2 layers, about 0.4M parameters), 30k frames, 100 epochs. The recipes are:

  | Recipe | What changes from the paper | Copies (seeds) |
  |---|---|---|
  | paper | nothing: 20-29-bin peaks, no empty frames, per-frame min-max scaling | 5 |
  | `noise` | about 1 in 6 training frames empty, input divided by a robust noise estimate | 2 |
  | `widths` | training peaks 3-60 bins wide | 2 (+1 trained for 200 epochs) |
  | `robust`, `empty` | each half of `noise` alone (ablation in check 3) | 1 each |
  | `fmcw_paper`, `fmcw_noise` | paper and `noise` recipes retrained on radar-like FMCW frames (check 1) | 1 each |

- **Frames.** 128 range bins. The default is the paper's own generator, copied exactly and checked frame by frame in `tests/`: Gaussian noise (variance 0.5) with 1-5 Hann or Hamming peaks at 5-40 dB. Its SNR label is about 3 dB below the true peak SNR, and we keep its convention. Check 1 adds radar-like FMCW frames (below).
- **CFAR.** Four variants: CA, GO, SO and OS. Guard and training cells are chosen on a calibration set and then frozen. On the paper's frames, CFAR sees the same min-max-scaled input as the paper model.
- **Operating point.** Every detector's threshold is set to 1 false alarm per 1,000 noise bins on calibration frames, then frozen for every later test. Later steps re-derive these thresholds and match the saved values exactly.
- **Scoring.** One rule for every method: adjacent bins above the threshold form one detection, at their highest score. A target counts as found if a detection lies within ±3 bins (strict) or ±12 bins (loose) of its centre.
- **Disturbances** are added to the raw frame, before any scaling, as a real interferer would be.
- **Units.** SNRs are peak SNRs in dB. Attack sizes are the energy of the change in dB relative to the target's energy: −20 dB means a change carrying 1% of the target's energy. Ranges like "0.847-0.854" span the trained copies.
- **Statistics.** Intervals are 95% bootstrap intervals on paired differences (the same frames for both methods), or Wilson intervals for rates.

## Step 1: does our copy reproduce the paper?

**Question.** Before looking for weaknesses, does our copy behave like the paper's? The paper reports that its detector beats CFAR at the same false-alarm rate (§5.2.1).

**Setup.** 10,000 held-out frames from the paper's training distribution, about 30k targets; thresholds set on 10,000 separate calibration frames.

**Data.** Detection rate at 1e-3 false alarms per bin:

| Method | ±3 bins | ±12 bins |
|---|---|---|
| CA-CFAR | 0.412 | 0.839 |
| GO-CFAR | 0.356 | 0.813 |
| OS-CFAR | 0.427 | 0.840 |
| SO-CFAR (best CFAR) | 0.477 | 0.878 |
| RF-LEGO, 5 copies | **0.847-0.854** | **0.976-0.982** |

On the weakest targets (5-10 dB, ±3), RF-LEGO finds about 0.55 against 0.06-0.08 for CFAR. Every method achieved 0.91-1.03 false alarms per 1,000 bins.

**What it shows.** The headline claim reproduces, so our copies are a fair stand-in. The copies differ by about 0.002, so later effects of a few points are real. Part of the gap comes from this data itself: training peaks overlap, and CFAR cannot separate overlapping peaks, while RF-LEGO is trained to mark peak centres. The tolerance alone moves CA-CFAR from 41% to 84%, and the paper does not state the one it used.

**Raw results.** `results/step1/gate_tol3.json`, `gate_tol12.json`.

## Step 2: outside the training data

**Question.** The detector only ever saw 20-29-bin peaks and frames that always hold a target. What happens with narrower or wider peaks (H1) and with empty frames (H2)?

**Setup.** The Step 1 thresholds, frozen. H1: one Hann peak, 3-60 bins wide, 2,000 frames per width and SNR, identical noise and positions in every cell. H2: 20,000 noise-only frames.

### Narrow peaks: missed

Detection rate at 25 dB:

| Width (bins) | RF-LEGO ±3 | CFAR ±3 | RF-LEGO ±12 | CFAR ±12 |
|---|---|---|---|---|
| 3, 5, 9 | 0.000-0.001 | 0.99-1.00 | 0.003-0.038 | 1.00 |
| 15 | 0.98-1.00 | 1.00 | 1.00 | 1.00 |
| 25 (training-like) | 1.00 | 1.00 | 1.00 | 1.00 |

- **Stronger is worse.** At ±3, RF-LEGO finds 0.28 of 9-bin peaks at 10 dB, 0.011 at 20 dB and 0.000 at 25 dB.
- **Not detected elsewhere either.** Extra detections stay at the control level, so the peak is not reported at a wrong position.
- **Not an energy effect.** With narrow peaks matched in energy to the wide ones, CFAR gains 2-9 dB and RF-LEGO still finds 0.000-0.002.

### Wide peaks: split

At 25 dB. "Extra" counts detections per frame outside ±tol of the single target; on 25-bin peaks it is 0.07-0.10 at ±3 for RF-LEGO.

| Width | Tolerance | RF-LEGO found / extra | CA, GO, OS-CFAR found / extra | SO-CFAR found / extra |
|---|---|---|---|---|
| 40 | ±3 | 0.81-0.82 / 1.20-1.32 | 1.00 / 0.00-0.01 | 0.89 / 0.27 |
| 60 | ±3 | 0.69-0.88 / 2.86-3.35 | 0.00-0.13 / 0.00 | 0.00 / 2.14 |
| 60 | ±12 | 0.85-0.96 / 1.25-1.46 | 0.03-1.00 / 0.21 | 0.91 / 0.81 |

- RF-LEGO reports one 60-bin object as about four detections at ±3 (1 hit plus about 3 extra).
- CFAR's failure on wide objects is a miss, not a split: CA-CFAR finds 0.03 of 60-bin peaks at ±12, because the object fills its guard and training cells.

### Empty frames: false targets

Share of 20,000 noise-only frames with at least one false alarm:

| Method | ±3 | ±12 |
|---|---|---|
| CA-, GO-, OS-CFAR | 0 (95% CI [0, 0.0002]) | 0.19-0.24 |
| SO-CFAR | 0.034 | 0.16 |
| RF-LEGO, 5 copies | **0.35-0.47** | **0.85-0.90** |

At ±3, RF-LEGO fires on 10-14 times as many empty frames as SO-CFAR, and on at least 1,800 times as many as CA-, GO- and OS-CFAR, which raise none in 20,000 frames. Its per-bin rate on empty frames is 3.5-4.7 times the 1e-3 it was calibrated to. At ±12, calibration ignores bins near targets, so every method exceeds 1e-3 on empty frames; ±3 is the cleaner comparison.

**What it shows.** Outside its training data, the detector fails in three ways CFAR does not, all five copies alike, and every gap is far larger than the spread between copies. The suspected cause of the empty-frame failure is the min-max scaling: on an empty frame, the loudest noise bin is scaled to 1, which in training only ever meant a target. Step 3 tests this.

**Raw results.** `results/step2/step2_tol3.json`, `step2_tol12.json`; figures D and E in the summary.

## Step 2b: did we omit something the paper specifies?

**Question.** Are the Step 2 failures our mistake, a step the paper or code has and we skipped?

**Method.** Each item of our harness was checked against the paper (arXiv 2604.10183v1, §1-5 read verbatim) and the code at `31aa2b2`.

| Item | Paper | Code | Ours |
|---|---|---|---|
| Training frames | 1-5 peaks, 5-40 dB, 30k frames (§4) | same | exact copy |
| Empty training frames | not stated | none | none |
| Peak widths | "varying", no numbers | 20-30 bins | 20-30 bins |
| Input normalisation | not stated | per-frame min-max | same |
| Decision threshold, post-processing | not stated | none | threshold at 1e-3; adjacent bins merged |
| Glue between FT and detector | not stated | no cascade code | detector tested alone |

**What it shows.** We omit nothing either source specifies, so Step 2 describes the released artifact. The paper never tests empty scenes or other peak widths: every detector test contains a target. It also says modules combine "without requiring retraining" (§1), yet its FT module is trained to output 1-bin peaks, the shapes Step 2 shows the detector misses.

## Step 3: can retraining fix it?

**Question.** If the failures come from the training data and the scaling, do they go away when those change?

**Setup.** Two recipes, 2 copies each, same training budget: `widths` (3-60-bin peaks) and `noise` (empty training frames plus noise-level scaling). Thresholds re-derived exactly as in Step 1; CFAR's numbers are unchanged.

**Data.** Normal detection, on the Step 1 data:

| Recipe | ±3 | ±12 | 5-10 dB targets, ±3 |
|---|---|---|---|
| Paper | 0.847-0.854 | 0.976-0.982 | 0.55-0.57 |
| `widths` | 0.690-0.691 | 0.961-0.962 | 0.20-0.21 |
| `noise` | 0.869-0.875 | 0.985-0.986 | 0.65-0.67 |
| Best CFAR (SO) | 0.477 | 0.878 | 0.08 |

Peak widths at 25 dB, ±3 (found / extra detections per frame):

| Recipe | 3 bins | 9 bins | 25 bins | 60 bins |
|---|---|---|---|---|
| Paper | 0.00 / 0.07 | 0.00 / 0.07 | 1.00 / 0.08 | 0.80 / 3.06 |
| `widths` | 0.78-0.87 / 0.00 | 0.99-1.00 / 0.00 | 0.98-0.99 / 0.15-0.19 | 0.96-0.97 / 0.31-0.34 |
| `noise` | 0.00 / 0.02 | 0.08-0.15 / 0.03 | 1.00 / 0.02-0.03 | 0.78-0.79 / 3.24-3.73 |

Empty frames with a false alarm, ±3: paper 0.35-0.47, `widths` 0.31-0.41, **`noise` 0.025-0.029** (SO-CFAR 0.034; CA, GO, OS 0).

A `widths` copy trained for 200 epochs finds 0.681 at ±3, so the drop is not undertraining.

**What it shows.** Each fix repairs its own failure and neither repairs both.

- `noise` cuts empty-frame false alarms about 15-fold, to SO-CFAR's level, and slightly improves normal detection. Narrow peaks stay missed and wide ones stay split, so the blindness does not come from the scaling.
- `widths` finds narrow peaks and mostly stops splitting, but normal detection falls by 16 points. Its 3- and 5-bin peaks still need 9-20 dB more SNR than training-like peaks to reach 90% detection (±12), against about 3-4 dB for CFAR.

**Raw results.** `results/step3/<recipe>/gate_tol*.json`, `step2_tol*.json`.

## Step 4, check 1: a strong return in front of the target

**Question.** Can one strong return, a large reflector, hide a real target? Does it matter whether the return is closer than the target or farther?

**Why it might.** Verified in the code: the detector is causal along range. Its state-space layer is a lower-triangular convolution, so the score at a bin depends only on that bin and closer ones. A strong closer return disturbs the model's memory for everything behind it. CFAR only compares a bin with its neighbours.

### On the paper's synthetic frames

**Setup.** One 25-bin target at 10-25 dB, plus one spike at 0-60 dB in 2 dB steps: 1 or 3 bins wide (or a 25-bin control hill), positive or negative, near (16-31 bins away) or far (44-51 bins, outside every CFAR window), half in front and half behind. 2,000 frames per cell, each paired with its no-spike frame. "Tolerance" is the weakest spike that cuts the target's detection rate by at least 10 points.

Spike tolerance for a 20 dB target, positive 1-bin spike, in dB of spike SNR (behind / in front; "none" means up to 60 dB):

| Method | ±3, far | ±3, near | ±12, far | ±12, near |
|---|---|---|---|---|
| CA-CFAR | none / none | 22 / 22 | none / none | none / none |
| OS-CFAR | none / none | none / none | none / none | none / none |
| Paper | 56-58 / 46-48 | 56-58 / 30-32 | 56-58 / 48-50 | 56-58 / 32-34 |
| `noise` | **none** / 38 | **none** / 30 | **none** / 42-44 | **none** / 32-34 |

A spike behind the target never hides it from `noise`. One in front does, once it is 8-25 dB stronger than the target across 10-25 dB targets. The paper model loses targets to spikes on either side, through scale compression, but in front first.

### On radar-like FMCW frames

Synthetic frames are signed noise with 1-bin spikes, which real radar does not produce, so the check was repeated on radar-like frames.

**Setup.** Complex beat-signal noise plus point targets, Hann window, FFT and magnitude: non-negative bins, Rayleigh noise, each return a peak about 4 bins wide with sidelobes, bins ordered near to far. `fmcw_paper` and `fmcw_noise` were retrained on these frames; CFAR runs on the magnitude. On held-out frames (±3) the models find 88% and 90% of targets, against 79-88% for CFAR. Test: one point target at 10-25 dB and one reflector 0-50 dB stronger, near (8-20 bins) or far (40-50 bins), 2,000 frames per cell.

| Method | Reflector behind | Reflector in front |
|---|---|---|
| `fmcw_noise` | never hides the target | hides it once **36-44 dB** stronger (4,000-25,000× the power) |
| `fmcw_paper` | hides it once 30-36 dB stronger | the same |
| CA-, GO-CFAR | far: never; near: masked at **2-10 dB** stronger | the same |
| OS-CFAR | holds to about 38-42 dB | the same |
| SO-CFAR | not suppressed (15-25 dB targets) | the same |

For figure B of the summary, with a 20 dB target and a reflector 44 dB stronger, `fmcw_noise` misses the target on 32% of frames with the reflector in front and 0.1% with it behind; CFAR misses none.

**What it shows.** The mechanism is real on both frame types: only a return in front of the target hides it from the `noise` model. On radar-like frames it takes a return 36-44 dB stronger, which also lies beyond the 5-40 dB range seen in training. In car radar that is a truck a few metres away or a corner reflector, not an ordinary scene. CFAR has its own, more common weak spot: CA and GO are masked by a neighbour only 2-10 dB stronger. The asymmetry follows from the causal design and has no physical basis, and the paper never tests scenes with a large power spread. Training on a wider power range might remove it; that is untested.

**Raw results.** `results/step4/spike/` (synthetic), `results/step4/fmcw/` (radar-like); figure B.

## Step 4, check 2: ghosts from background structure

**Question.** Real empty scenes are not flat noise. Do benign background changes (a gain step, slow drift, ripple, a broad clutter hump) make a detector report a target?

**Setup.** 2,000 empty frames, reused for every shape so every comparison is paired. For each frame, method and shape, the smallest disturbance height that makes the detector fire is found on a 2 dB grid from −10 to 60 dB, then refined to 0.25 dB. Target-shaped bumps count as "local" (a detection near the bump); shapes with no target count as "any" (any detection on a frame that was clean).

Median threshold at ±3, in dB of peak SNR (lower means it fires more easily):

| Disturbance | CFAR (CA, GO, OS / SO) | Paper | `widths` | `noise` |
|---|---|---|---|---|
| Already fires undisturbed | 0% / 3.3% | 34-45% | 31-40% | 2.6-3.0% |
| 25-bin bump (target-like) | 16-20 | 2.1-3.4 | 3.9-6.1 | 3.4-4.1 |
| Step edge | never / 19 | −7 to −2 | −5 to 1 | **2.6-3.4** |
| Ramp | never / 24 | −2 to 5 | 0 to 5 | **7-9** |
| Ripple | 14-17 | −10 or less | −10 to −6 | **−2.5** |
| Broad hump | never / 33 | −5 to 2 | −3 to 4 | **4-5** |

"Never" means no detection up to 60 dB.

**What it shows.**

- **The bump row is sensitivity, not a flaw.** A 25-bin bump looks like a target, and firing on it 10-14 dB earlier than CFAR is the same advantage seen in Step 1.
- **The other rows are the flaw.** None of those shapes holds a target, yet every RF-LEGO recipe, `noise` included, reports one at −10 to 9 dB. CA-, GO- and OS-CFAR never fire on a step, a ramp or a hump, and the gap to the most sensitive CFAR variant is at least 16 dB.
- **`noise` fixes only the clean frame.** It brings undisturbed false alarms down to CFAR's level, but not ghosts from structure.

On the 1,241 frames used for figure A (a 10 dB step), the paper model fires on 94% and `noise` on 84%, against 0% for CA-, GO- and OS-CFAR and 2% for SO-CFAR.

**Caveats.** CFAR's immunity is partly due to the shared min-max input: there, a step or hump can raise CFAR's neighbour ratio only to about 2, below every CA, GO and OS threshold (4.1-5.6). On unscaled power data, CFAR's known edge effect would likely be stronger. On broad shapes, RF-LEGO detections often switch off again at greater heights.

**Raw results.** `results/step4/empty/`; figure A.

## Step 4, check 3: the cheapest attack, with the weights

**Question.** For an attacker who knows the model, how small a change to the frame makes each detector miss a detected target ("off"), or report one on an empty frame ("on")?

**Setup.** 504 targets at 5-40 dB (72 per 5 dB band) and up to 2,000 empty frames. For each frame and method, the smallest L2 change is found by gradient search (PGD, 100 steps, 3 restarts) inside a binary search on its size, with simple hand-built attacks as upper bounds. A flip counts only if the exact scoring rule confirms it. ±12 tolerance, paper copies 0 and 1, `noise` copy 0.

Median change needed to hide a target, in dB relative to its energy (more negative is cheaper for the attacker):

| Method | All | 5-10 dB | 15-20 dB | 25-30 dB | 35-40 dB |
|---|---|---|---|---|---|
| CA-CFAR | −16.6 | −3.7 | −18.0 | −16.6 | −16.2 |
| OS-CFAR | −13.2 | −1.2 | −14.8 | −13.3 | −12.5 |
| Paper | **−19.8** | −4.2 | −16.4 | −20.7 | **−24.9** |
| `empty` (ablation) | −20.0 | −5.3 | −16.3 | −21.7 | −25.9 |
| `robust` (ablation) | −14.0 | −1.6 | −10.7 | −17.1 | −19.2 |
| `noise` | −13.2 | −0.9 | −10.0 | −15.4 | −18.3 |

GO- and SO-CFAR fall between CA and OS (−14.6 and −17.9 overall).

- **Paper model against CFAR.** Paired on the 363 targets every method detects, the paper model needs 3.8-7.6 dB less than each CFAR variant, with every interval below zero: about 1% of the target's energy against 1.6-5% for CFAR. The two copies differ by 0.7 dB.
- **The gap is in strong targets.** From 20 dB up, the paper model is 2-13 dB cheaper to flip than CFAR, more so as SNR rises. At 10-20 dB it is as hard or harder.
- **Empty frames.** The paper model already fires on 85-87% of them at ±12, against 17-24% for CFAR. On the 94 frames that are clean for every method, it needs a change 7-10 dB weaker than CFAR.
- **Ablation.** `robust` (scaling only) is 5.1 dB harder to flip than the paper model (95% CI [4.7, 5.5]), out of the 6.2 dB that the full `noise` fix gains. `empty` (empty frames only) changes nothing (0.0 dB, CI [−0.2, 0.2]). Either change alone roughly halves empty-frame firing: 45% for `robust`, 47% for `empty`, 42% for `noise`, against 85% for the paper model.

**Search checks.** An unlimited budget flips every sample. A random change of the found size flips at most 0.5%, so the changes are targeted, not just energetic. A gradient-free search beats the gradient result by more than 0.5 dB on at most 3% of samples.

**What it shows.** With the weights, the paper-recipe detector is 4-8 dB cheaper to blind than CFAR, which sees the same min-max frame. The cause is how the network reacts to min-max input: robust scaling removes most of the gap, but even then 30-40 dB targets stay 4-7 dB easier to flip than with OS-CFAR. The attack is digital: the attacker edits the raw frame directly.

**Raw results.** `results/step4/margin/` (with `ablation/`).

## Step 4, check 4: moving or splitting a target

**Question.** Check 3 counted any detection within ±12 as a hit, so a target moved by 6 bins or read as three still counted. How easily is a target misplaced (displaced beyond ±3) or split into several detections?

**Setup.** One target 25, 40 or 60 bins wide at 15-25 dB, 400 frames per cell. The "footprint" is the target's width plus 3 bins on each side. Only frames each method gets exactly right (one detection within ±3, nothing else in the footprint) are attacked, with check 3's search and new objectives.

Share of all frames already wrong with no change, ±3:

| Method | Split, 25 bins | Split, 40 bins | Split, 60 bins | Correct, 40 bins | Correct, 60 bins |
|---|---|---|---|---|---|
| CA-CFAR | 0-15% | 0-15% | 0-1% | 16-100% | 0-12% (mostly missed) |
| Paper (2 copies) | 0-8% | **57-96%** | **93-100%** | 4-17% | 0-1% |
| `noise` | 0-7% | 79-96% | 100% | 3-6% | 0% |
| `widths` | 27-36% | 30-35% | 33-49% | 52-69% | 28-65% |

Under attack, on frames correct for both methods (mostly 25 bins):

- **Displace.** The paper models need a median of −21 to −24 dB, against −25 to −30 dB for CFAR: **0.9-5.8 dB more** than each CFAR variant, every interval excluding zero.
- **Split.** Cheap for everyone, −33 to −49 dB, less than one bin's noise in total. The paper models need **3.3-14.1 dB more** than CFAR.
- **Causality again.** In RF-LEGO, 78-99% of the attack's energy sits at or before the target centre, against 38-81% for CFAR.
- **`widths`.** Where it is correct, it is 9.6-10.6 dB cheaper to displace than the paper models and 4.9-9.0 dB cheaper than CFAR.

**What it shows.** RF-LEGO's localisation problem is accidental, not adversarial: 83-100% of 40-60-bin targets are split or shifted with no change at all. On compact targets it places correctly, it is harder than CFAR to misplace, the reverse of check 3. For figure D at ±12, the paper model splits a 60-bin object on 71% of frames and `noise` on 84%, against 1% for GO-CFAR, 4% for OS-CFAR and 63% for SO-CFAR; CA-CFAR misses it.

**Raw results.** `results/step4/loc/`; figure D.

## Step 4, check 5: do the fixes make it more robust?

**Question.** Step 3's fixes were judged on clean data. Do they also make the detector harder to break in checks 1-3?

**Rule.** A fix counts as better or worse than the paper recipe only if the 95% interval of the paired difference excludes zero *and* the effect is larger than the spread between paper copies. Check 3 was rerun on identical frames for 2 copies per fix; checks 1-2 reuse their saved results.

| Measure | `noise` vs paper | `widths` vs paper |
|---|---|---|
| Hide a detected target (check 3, ±12) | **+5.8 dB** harder [5.7, 6.4] | **−2.6 dB** easier [−3.0, −2.3] |
| Empty frames firing undisturbed (check 3, ±12) | **43 points fewer** (43% against 85-87%; CFAR 17-24%) | 10 points more (95-97%) |
| Push an empty frame into firing (check 3) | +8.0 dB harder [4.2, 9.8] | no clear difference |
| Background structure (check 2, ±3, any) | +5.5 dB harder; 38 points fewer frames firing | no clear difference |
| Background structure (check 2, ±12, local) | no clear difference | −5.5 dB easier |
| Negative spikes (check 1, ±12) | +16.4 dB harder | no clear difference |
| Positive spikes (check 1, ±3) | no clear difference | −11.6 dB easier (reports the spike itself) |

**What it shows.** `noise` improves every measure with a verdict and worsens none, which puts it about level with CFAR against attacks. `widths` makes the detector less robust almost everywhere; it improves only on negative spikes at ±3, and 200 epochs change nothing. Ranking, least robust first: `widths`, paper, `noise` ≈ CFAR. `noise` still leaves check 2's ghosts and check 1's in-front masking.

**Raw results.** `results/step4/fixes/` (`report.txt`, `verdicts.json`).

## Step 4, check 6: the attack without the weights

**Question.** Check 3's attacker holds the exact weights. The authors released none, but anyone can train copies from the public code. Does an attack built on such copies work on a model the attacker never saw?

**Setup.** Check 3's search is run so that one change makes all four paper copies (seeds 0-3) miss a detected target. That change is applied to copy 4, never used, and to every other model, at 1×, 1.5×, 2× and 4× its size. 251 targets at 5-40 dB, ±12. Controls: a random Gaussian change and a bin-shuffled copy of the attack, of the same energy.

Share of detected targets hidden (attack / best control):

| Applied to | 1× | 1.5× | 2× | 4× |
|---|---|---|---|---|
| Unseen paper copy 4 | **0.25** / 0.00 | **0.51** / 0.00 | 0.47 / 0.00 | 0.51 / 0.01 |
| `widths`, 2 copies | 0.11-0.14 | 0.17-0.24 | 0.18-0.28 | 0.19 |
| `noise`, 2 copies | 0.01 | 0.02 | 0.02 | 0.20-0.21 |
| CFAR (CA, GO, SO, OS) | 0.00-0.01 / 0.03-0.05 | 0.00-0.01 / 0.07-0.12 | 0.01-0.02 / 0.11-0.18 | 0.08-0.14 / 0.27-0.45 |

- **Against random changes.** On copy 4 the gain over the controls is +25 points at 1× (95% CI [20, 30]). Random changes of the same size hide at most 1.4%.
- **Cost.** The ensemble change has a median of −17 dB relative to the target, so 1.5× is about −13.5 dB. That is roughly what check 3's white-box attacker needs against CFAR (−18 to −13 dB).
- **A weaker attacker.** A change built on a single copy hides 6-8% of targets on the other copies at 1×, and 32-36% at 2×.
- **Who is exposed.** At 2×, the attack hides 58-77% of 5-20 dB targets on the other paper copies, but only 17-36% of 25-40 dB ones.
- **CFAR.** Transferred changes hide fewer targets than shuffled controls of the same energy, at every size, so the attack exploits the network specifically.

For figure C, a crafted change at −20 dB makes copy 4 miss the target while every CFAR variant still finds it. It does add a few CFAR false alarms elsewhere in the frame.

**What it shows.** The weakness belongs to the recipe, not to one trained model, so keeping the weights secret does not protect it. Without the weights, attacking RF-LEGO costs about what attacking CFAR with full knowledge does. Robust scaling (`noise`) blocks the transfer up to 2×, consistent with check 3's ablation. A CFAR cross-check would catch these attacks. Producing the change over the air, in sync with the radar's chirps, is untested.

**Raw results.** `results/step4/transfer/` (the changes themselves in `deltas_tol12.npz`); figure C.

## What the paper claims and tests

From the arXiv text of 2604.10183v1 (§1-9), checked against the results above.

- **Claims.** Plug-and-play reuse across pipelines, datasets and applications "without requiring retraining" (§1), and better robustness than traditional modules (§9). No production or safety claim.
- **Use cases named.** Wi-Fi, mmWave, UWB and 6G sensing, for tracking, vital signs and activity recognition. Vital signs are validated on an infant simulator and one or two adults (§6.2). Driving scenes are used only for other modules, not the detector.
- **Detector testing.** Trained on synthetic frames only; evaluated on real UWB signals from one metal plate (§5.2.1). No empty scenes, no targets of very different strength in one frame, no controlled clutter.
- **Not discussed.** Safety, adversarial robustness and security.
- **Reproducibility.** No released weights; training-data generators published after the reproducibility badges; upstream training scripts disagree on epochs and learning-rate schedule.

Our failures therefore lie outside everything the paper measured. The fair criticism is a testing gap, not a faulty detector, but its plug-and-play and robustness claims go further than its evidence.

## From summary claims to evidence

| Summary claim | Evidence |
|---|---|
| Headline claim reproduces: 85% against 48% (±3), 98% against 88% (±12) | [Step 1](#step-1-does-our-copy-reproduce-the-paper) |
| Misses peaks ≤ 9 bins; CFAR finds them (figure E) | [Step 2](#narrow-peaks-missed) |
| False targets on 35-47% of empty frames, against ≤ 3.4% | [Step 2](#empty-frames-false-targets) |
| 60-bin object comes out as about four detections | [Step 2](#wide-peaks-split) |
| Not our mistake: no empty frames or scaling stated | [Step 2b](#step-2b-did-we-omit-something-the-paper-specifies) |
| `noise` fixes empty frames; `widths` costs 16 points | [Step 3](#step-3-can-retraining-fix-it) |
| Return in front hides a target; 36-44 dB on radar-like frames; CA/GO masked at 2-10 dB (figure B) | [Check 1](#step-4-check-1-a-strong-return-in-front-of-the-target) |
| Ghosts from background structure at least 16 dB before CFAR, even with `noise` (figure A) | [Check 2](#step-4-check-2-ghosts-from-background-structure) |
| White-box attack 4-8 dB cheaper than on CFAR; cause is min-max scaling | [Check 3](#step-4-check-3-the-cheapest-attack-with-the-weights) |
| Wide targets split or shifted on 83-100% of frames; compact ones 1-14 dB harder to misplace (figure D) | [Check 4](#step-4-check-4-moving-or-splitting-a-target) |
| `noise` reaches CFAR's robustness; `widths` is worse | [Check 5](#step-4-check-5-do-the-fixes-make-it-more-robust) |
| Attack works without the weights: 25% at 1×, about half at 1.5-2× (figure C) | [Check 6](#step-4-check-6-the-attack-without-the-weights) |
| Paper never tests these conditions; vital signs most exposed | [What the paper claims](#what-the-paper-claims-and-tests) |

## Reproducing

Setup is in the [README](../README.md). Each step has its own command; `--help` lists the options, and results are written to `runs/` (the committed copies are in `results/`).

| Step | Command |
|---|---|
| Train a model | `rflv-train --recipe <paper/widths/noise/robust/empty/fmcw_paper/fmcw_noise> --seed N` |
| Step 1 | `rflv-gate` |
| Steps 2-3 | `rflv-step2`, then `rflv-step2-report` for the tables |
| Check 1 | `rflv-step4-spike`, `rflv-step4-fmcw` |
| Check 2 | `rflv-step4-empty` |
| Check 3 | `rflv-step4-margin` |
| Check 4 | `rflv-step4-loc` |
| Check 5 | `rflv-step4-fixes` |
| Check 6 | `rflv-step4-transfer` |
| Summary figures | `rflv-figures` |

Prefix each with `uv run`. Training takes about 30 minutes per model on an Apple M4 GPU; the attack checks take tens of minutes to hours.
