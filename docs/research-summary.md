# Is the RF-LEGO detector more fragile than CFAR?

A summary of the robustness study in this repository. Design, commands and numbers for each step are in [experiments.md](experiments.md), and raw results are in [`results/`](../results/).

## 1. Context

**The paper.** [RF-LEGO](https://arxiv.org/abs/2604.10183) (MobiCom 2026) replaces hand-designed blocks of an RF sensing pipeline with small learned modules: a frequency transform, a beamformer and a target detector. Each module keeps the structure of the classical algorithm it replaces, and the paper says the modules can be combined "without requiring retraining". It targets Wi-Fi, mmWave, UWB and 6G sensing, for people tracking, vital signs, activity recognition and driving scenes.

**The module we study: the detector.** A radar measures a *range profile*: how much energy comes back from each distance ("range bin"). The detector decides which bins contain an object.

- **CFAR** (Constant False Alarm Rate) is the classical choice and is used in most radars today. For each bin, it averages the bins around it and reports a target if the bin stands out by a fixed factor. It is simple, local and predictable.
- **The RF-LEGO detector** is a small neural network (a state-space model, about 0.4M parameters). It reads the whole profile from near to far, carrying a memory along the way, and outputs a score per bin. It is trained only on synthetic frames: Gaussian noise with 1-5 bell-shaped peaks, 20-29 bins wide.

The paper reports that the learned detector finds clearly more targets than CFAR at the same false-alarm rate.

**Why it matters.** The detector is the first decision in the chain. Whatever it misses or invents is passed on to the tracker, the alarm or the braking logic. A learned detector decides in a very different way from CFAR, so it may also fail in different ways, and the paper never tests the situations where that would show.

## 2. The problem

> **Does replacing CFAR with the RF-LEGO detector open failure modes that CFAR does not have?**

**In scope:** anything that makes the learned detector *more brittle than CFAR on the same input*. That means it misses, invents or misplaces a target where CFAR does not, or it can be broken with less signal energy. This covers two sources:
- **Accidental:** ordinary scenes, such as an empty room, a gain change, a large object close to the sensor or a strong reflector.
- **Malicious:** an attacker who adds a small, crafted signal to make a target disappear, appear or move.

**Out of scope:** generic denial of service. A jammer with enough power blinds any detector, learned or classical, so that tells us nothing about the learned design.

**How we measure it:** for each failure, the weakest disturbance (in dB of energy) that triggers it, for both detectors on the same frames. If the learned detector breaks at a lower level, it is more brittle there.

## 3. Ground rules for a fair comparison

- **No released weights.** We trained our own copies from the public code with the paper's recipe: 5 independent copies (seeds), and 1-2 for the later checks.
- **Same input for everyone.** Every detector sees the same frames: the paper's synthetic generator, plus radar-like FMCW frames for one check. The four CFAR variants are CA, GO, SO and OS.
- **Same operating point.** Each detector's threshold is set so it raises a false alarm on 1 in 1,000 noise bins, then frozen for every test.
- **Same scoring.** Adjacent bins above the threshold form one detection. A target counts as found if a detection lies within ±3 bins (strict) or ±12 bins (loose).
- **Disturbances go into the raw signal**, before any scaling, like a real interferer would.

## 4. The experiments: strategy and findings

The study moves from "does it work" to "where does it break by accident" to "how cheaply can it be broken on purpose".

### Phase A: reproduce the claim (Step 1)

Before criticising, we checked that our copies behave like the paper's.

**Finding:** they do. On the paper's own data, they find 85% of targets against 48% for the best CFAR (±3 bins), and 98% against 88% (±12). The headline claim holds.

### Phase B: step outside the training data (Steps 2-3)

The detector has only seen 20-29-bin peaks and frames that always contain a target. Real scenes don't follow these rules, so we tested what happens outside them.

**Step 2 findings:**
- **Narrow peaks:** it misses almost every peak 9 bins wide or narrower, even when strong (25 dB), while CFAR finds them all.
- **Empty frames:** it reports false targets on 35-47% of empty frames, against at most 3.4% for CFAR.
- **Wide objects:** a 60-bin object comes out as about four detections.
- **Not our mistake:** the paper and code have no empty training frames and never state how inputs are scaled.

The root cause of the empty-frame failure is the input scaling. Each frame is divided by its own loudest bin, so on an empty frame the loudest noise bin looks exactly like a target did in training.

**Step 3, can it be fixed by retraining?**
- **`noise` recipe** (empty frames added, input divided by the noise level): false targets on empty frames fall to about 3%, level with CFAR. Normal detection does not suffer.
- **`widths` recipe** (trained on 3-60-bin peaks): narrow peaks are found again, but normal detection drops from 85% to 69%. Training twice as long does not recover it.

### Phase C: stress and attack (Step 4, six checks)

Each check probes one kind of brittleness. Where possible it runs on the paper model, the two fixed models and CFAR.

| # | Question | What it unveiled |
|---|---|---|
| 1 | Can a strong return hide a target? | A much stronger return **closer** to the radar can hide a target from the learned detector, because it reads the profile near to far. On radar-like frames this needs a return 36-44 dB stronger. CFAR is never affected by a distant return, but CA- and GO-CFAR are masked by a *neighbour* only 2-10 dB stronger. |
| 2 | Does harmless background structure create ghosts? | Gain steps, slow drift, ripple and broad clutter humps make **every** learned model, including `noise`, report targets at least 16 dB below what CFAR needs. CA-, GO- and OS-CFAR never fire on a step, a ramp or a hump. |
| 3 | How cheap is it to hide a target on purpose (attacker knows the model)? | A strong target disappears with a change of about 1% of its energy, 4-8 dB less than CFAR needs. A follow-up that changed one thing at a time traced this to the min-max input scaling. |
| 4 | Can a target be moved or split? | With no attack at all, 83-100% of wide (40-60-bin) targets are already split or misplaced. Compact targets that it places correctly are 1-14 dB **harder** than with CFAR to move or split. |
| 5 | Do the Step 3 fixes help robustness? | `noise` brings attack resistance to CFAR's level, and nothing gets worse. `widths` makes the detector less robust almost everywhere. |
| 6 | Does the attack need the model's weights? | No. An attacker trains copies from the public code and attacks those. On an unseen copy, the attack hides 25% of targets at the same energy and about half at 1.5-2×. That costs roughly what attacking CFAR with full knowledge does. It barely works on `noise` and not on CFAR. |

## 5. Examples: where the learned detector breaks and CFAR does not

Each figure is one real frame, scored by our committed models and by CFAR at their frozen thresholds; `uv run rflv-figures` redraws them. The top panel is the received signal across range, near to far. Below it, each row is one detector, and a triangle marks each object it reports. The grey band is where a report counts as finding the target. Each frame is the first that shows the behaviour, and the caption gives how often that happens over all frames of the same kind (counts in [`figures/figures.json`](figures/figures.json)).

### A. Ghost target from a gain step (accidental, check 2)

![A gain step on an empty frame: both RF-LEGO models report objects at the edge, no CFAR variant does](figures/a_step_ghost.svg)

The frame holds only noise and a step in the background level, 10 dB high, as when receiver gain changes or rain or ground clutter begins. Over 1,241 empty frames, the step makes the paper model report an object on 94% of them and the `noise` fix on 84%. CA-, GO- and OS-CFAR never do, and SO-CFAR does on 2%. The learned detector has only ever seen noise and bumps, so an edge looks like the start of a bump. In practice, this is a phantom object in an empty room or lane, even after the `noise` fix.

### B. A strong reflector in front hides a target behind it (accidental or planted, check 1)

![Radar-like frames: a reflector 44 dB stronger in front of the target hides it from RF-LEGO but not from CFAR; behind the target it does not](figures/b_reflector_in_front.svg)

These are radar-like FMCW range profiles in dB: a 20 dB target and a reflector 44 dB stronger, such as a truck a few metres away or a corner reflector.
- **In front** (top), the `noise` model misses the target on 32% of frames.
- **Behind** (bottom), it misses on 0.1%, because it reads the profile near to far and a huge return disturbs its memory for everything after it.
- **CFAR** compares the target only with its neighbours, so it misses none on either side.
- **The paper recipe** misses every time on both sides, because one huge return squashes the whole frame when it is scaled by its loudest bin.

The same geometry is built into vital-sign sensing, where the skin or chest-wall return always sits in front of the breathing signal. To be fair to RF-LEGO, CA- and GO-CFAR have their own weak spot when the strong object is right next to the target (2-10 dB stronger).

### C. A small crafted signal erases a target (malicious, checks 3 and 6)

![A crafted change at -20 dB of the target's energy makes an unseen RF-LEGO copy miss the target, while every CFAR still finds it](figures/c_crafted_attack.svg)

The change, at -20 dB (1%) of the target's energy, was built on four copies trained from the public code and applied to a fifth, unseen copy. That copy loses the target, while every CFAR variant still finds it. The change does add a few false alarms elsewhere for CFAR. Over 251 targets, the same kind of change hides 25% of them from the unseen copy at the same energy, and at most 1.4% from any CFAR variant. The attacker doesn't need the deployed weights. Robust input scaling (`noise`) blocks most of this attack.

### D. A large, close object reported as several objects (accidental, check 4)

![A 60-bin object: the paper model reports several objects inside it, GO- and OS-CFAR report one](figures/d_wide_split.svg)

The frame holds one object 60 bins wide at 25 dB, like a car or wall close to the sensor. Over 400 such frames, at the ±12 setting, the paper model splits the object into two or more reports on 71% and the `noise` fix on 84%. GO-CFAR splits 1% and OS-CFAR 4%, while SO-CFAR splits 63% and CA-CFAR misses it altogether. A tracker downstream would see phantom tracks or a wrong distance.

### E. A sharp peak is invisible (accidental, Step 2)

![A 5-bin peak at 25 dB: both RF-LEGO models report nothing, every CFAR variant finds it](figures/e_narrow_missed.svg)

The frame holds one strong but narrow peak, 5 bins wide at 25 dB. Both RF-LEGO models miss it on all 400 frames, while CFAR finds it on 99-100%. Peak width in bins depends on the radar's resolution and on the processing before the detector, not on the object's size. RF-LEGO's own FT module is trained to output 1-bin peaks, so wiring it straight into the detector, as the plug-and-play claim suggests, would feed it exactly the shapes it misses.

## 6. Conclusion

### CFAR vs the RF-LEGO detector

The learned detector's advantage is real but narrow. It is more sensitive than CFAR on targets that look like its training data: compact, bell-shaped peaks in plain noise. Outside that, it is more brittle than CFAR in five ways:

| Situation | RF-LEGO detector | CFAR |
|---|---|---|
| Empty scene with gain steps, drift or clutter edges | ghost targets at least 16 dB earlier | ignores them (CA, GO, OS) |
| Very strong return closer than the target | can lose the target (36-44 dB) | unaffected unless the return is a direct neighbour |
| Deliberate attack to hide a target | 4-8 dB cheaper; works without the weights | harder; transferred attacks fail |
| Large or close objects (40-60 bins) | split or misplaced 83-100% of the time | GO-CFAR keeps them mostly whole |
| Narrow peaks (≤ 9 bins) | missed | found |

It is better than CFAR in two places. Strong *neighbours* mask CA- and GO-CFAR earlier, and correctly placed compact targets are harder to move or split.

**Fixes.** The `noise` recipe (empty training frames plus noise-level scaling) closes the attack gap and the clean-empty-frame false alarms. It does **not** fix ghosts from background structure or masking by very strong returns in front. Training on wider peaks fixes blindness to narrow peaks but makes everything else worse.

**About the paper.** None of these are bugs. They are situations the paper never tests: it trains on clean synthetic peaks, validates the detector on a metal plate, and doesn't discuss safety or attacks. Its plug-and-play and robustness claims go further than that evidence.

### What it means in practice

- **Car radar.** The bigger risk is accidental: guardrails, gain changes and large nearby vehicles can create phantom, split or misplaced tracks. Hiding a pedestrian behind a reflector needs something truck-sized and close. A crafted-signal attacker becomes plausible because the code is public, but whether such a signal can be sent over the air in sync with the radar is untested. Use the learned detector only behind a CFAR cross-check.
- **Medical and vital-sign sensing.** This is probably the most exposed use, because a strong surface return always lies in front of the target signal (figure B). It is untested here and should be validated on real recordings before anyone relies on it.
- **Indoor occupancy and smart buildings.** Empty rooms with slow drift or wall clutter would show ghost occupants (figure A).
- **Where it fits.** Compact, distant targets (a person or drone at long range), low clutter and no adversary. There its extra sensitivity pays off.
- **Before deployment.** It needs:
  - clutter-aware training over the full power range, including edges, drift and strong in-front reflectors;
  - noise-level input scaling;
  - a CFAR or noise-floor gate on its output;
  - validation on recorded data from the target environment.

### Limits of this study

- Frames are synthetic, plus radar-like simulated FMCW frames for check 1; nothing has been confirmed on recorded radar data.
- Later checks use 1-2 trained copies per model.
- CFAR's immunity to background structure partly depends on running it on the same min-max-scaled input.
- Attacks are digital. Over-the-air feasibility is not tested.
