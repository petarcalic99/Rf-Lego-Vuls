# Rf-Lego-Vuls

This repository tests whether the learned target detector from [RF-LEGO](https://github.com/aiot-lab/RF-LEGO) (MobiCom 2026) is more fragile than classical CFAR, either by accident or under attack.

**Start here:** the [research summary](docs/research-summary.md) covers the context, the question, the experiments, figures of each failure and the conclusions on one page.

## What was done

1. **Reproduced the claim.** We trained five copies of the detector from the public code (no weights are released). On the paper's own data they beat every CFAR variant.
2. **Tested data outside training.** The copies miss narrow peaks, split wide objects and report false targets on empty frames, where CFAR does not.
3. **Retrained with two fixes.** `noise` (empty training frames plus noise-level scaling) removes the empty-frame false alarms. `widths` (wider range of peak widths) restores narrow peaks but costs normal detection.
4. **Stressed and attacked it in six checks:**
   - a strong return in front of a target;
   - background structure in empty scenes;
   - the smallest change that hides a target;
   - moving or splitting a target;
   - whether the fixes help;
   - whether attacks work without the model's weights.

**Outcome:** the detector is more sensitive than CFAR on clean, compact targets. It is more brittle than CFAR in five ways:
- ghost targets from background structure;
- targets hidden behind very strong returns in front of them;
- cheaper crafted attacks, which also work without the weights;
- large objects split into several;
- narrow peaks missed.

The `noise` fix closes the attack gap and the clean-frame false alarms, but not the other weaknesses.

## Conclusions

The weaknesses have two sources:

- **Input scaling.** Per-frame min-max scaling was a poor choice for robustness, though not for normal detection. It causes most of the attack weakness: dividing by a noise estimate instead closes 5.1 of the 6.2 dB attack gap and halves false alarms on empty frames. Even with that fix, strong targets stay 4-7 dB easier to hide than with OS-CFAR.
- **Incomplete training data.** The model only saw clean, bell-shaped peaks in plain noise. That is why it creates ghosts from clutter, loses targets behind strong returns in front and splits large objects. Fixing this is not just a matter of adding more varied data: training on wider peaks fixed narrow peaks but made everything else worse. It needs deliberate, clutter-aware training.

We never changed the architecture, so we cannot say whether the model itself also limits what it can learn. Until these are fixed, the detector should run only behind a CFAR cross-check, and it should be validated on recorded radar data.

## Follow-up study: are these mistakes specific to this paper or systemic?

### Papers reviewed

We chose detectors that make the same decision as CFAR, are published at established radar, signal-processing or sensing venues, and differ in design. We also included RF-LEGO's own baseline and precursor.

| Paper | Why it is included | Input scaling | Training data |
|---|---|---|---|
| [CFARnet](https://arxiv.org/abs/2208.02474), Signal Processing 2024 ([code](https://github.com/wiesel-lab/cfarnet)) | reference work on keeping the false-alarm rate constant in a learned detector | none | synthetic, half of it noise only |
| [Feintuch et al.](https://arxiv.org/abs/2210.12042), IEEE TAES 2023 | multi-target detection in heavy clutter, compared with CFAR | by clutter level | clutter and empty frames |
| [RaDelft detector](https://arxiv.org/abs/2406.04723), IEEE TRS 2024 ([code](https://github.com/RaDelft/RaDelft-Dataset)) | learned detector on recorded road data, compared with CFAR | fixed constant | recorded |
| [RadarHD](https://arxiv.org/abs/2206.09273), ICRA 2023 ([code](https://github.com/akarsh-prabhakara/RadarHD)) | replaces CFAR points with a learned map | **min-max on each frame** (log scale) | recorded |
| [SLNet](https://www.usenix.org/system/files/nsdi23-yang-zheng.pdf), NSDI 2023 ([code](https://github.com/SLNetRelease/SLNetCode)) | learned spectrum clean-up, shares an author with RF-LEGO | **each spectrum by its own peak** | clean synthetic, never empty |
| [CFARNet for rainbow-beam radar](https://arxiv.org/abs/2505.10150), IEEE/CIC ICCC 2025 ([code](https://github.com/SJTU-WirelessAI-Lab/CFARNet)) | replaces CFAR with a network, cited by RF-LEGO | fixed log | clean synthetic, never empty |
| [Deep Radar Detector](https://arxiv.org/abs/1906.12187), IEEE RadarConf 2019 | early learned detector on raw radar data | not stated | calibration recordings |
| [NeuroDet](https://arxiv.org/abs/2410.22774), 2024 preprint ([code](https://github.com/aiot-lab/NeuroDet)) | RF-LEGO's precursor | background subtraction | recorded |
| [DL-CFAR](https://ieeexplore.ieee.org/document/8891420), IEEE VTC 2019 | RF-LEGO's learned baseline | not read yet (paywalled) | not read yet |

### Conclusion so far

- **Scaling each frame by its own values is not unique to RF-LEGO.** RadarHD and SLNet do it too, so an empty frame is stretched to full scale there as well. It is a choice rather than a necessity: at least five of the nine avoid it. We have only measured the harm on RF-LEGO.
- **Training on clean data without empty frames also recurs**, in SLNet and the rainbow-beam CFARNet. CFARnet and Feintuch et al. show the alternative. A 2026 preprint by [Bauw](https://arxiv.org/abs/2602.09597) measures the cost: without empty profiles its detector does worse than CA-CFAR, with them it does better.

### Next steps

RF-LEGO has both weaknesses at once, so we will test detectors that have only one of them, using the checks in this repository (empty frames with background structure, a strong return in front, extended targets, attack margin against CFAR).

| Test | What it isolates | Result to look for |
|---|---|---|
| RadarHD | per-frame scaling, with recorded training data | False alarms on empty frames and a cheap attack would show that scaling alone is harmful. |
| Rainbow-beam CFARNet | clean training data, with fixed scaling | Ghosts and hidden targets would show that training data alone is harmful. |
| CFARnet | neither | A steady false-alarm rate under gain steps and drift would show that empty frames are enough. Otherwise clutter is needed in training too. |
| RF-LEGO retrained on upstream's newer generator | a noise-floor step in training | Fewer ghosts at gain steps would show that upstream's change helps. |

If the first two fail in the same way as RF-LEGO, the weaknesses are systemic.

## Layout

| Path | Contents |
|---|---|
| [`docs/research-summary.md`](docs/research-summary.md) | One-page summary, figures and conclusions |
| [`docs/experiments.md`](docs/experiments.md) | The evidence: setup, data and findings for every step |
| `src/rflvuls/` | Data generators, CFAR, scoring, training and one module per experiment |
| `results/` | Committed results of every step (JSON and printed reports) |
| `models/` | Committed trained detectors: paper recipe (5 seeds), the fixes, and the radar-like (FMCW) models |
| `docs/figures/` | Figures for the summary, rendered by `uv run rflv-figures` |

## Setup (macOS on Apple silicon, or Linux)

Requires [uv](https://docs.astral.sh/uv/) (`brew install uv`).

```bash
git clone https://github.com/petarcalic99/Rf-Lego-Vuls.git
cd Rf-Lego-Vuls
git checkout claude/focused-keller-d6dmcm
uv sync --extra dev
uv run pytest -q
```

To redraw the summary's figures from the committed models and results (CPU, under a minute):

```bash
uv run rflv-figures
```

To rerun any experiment, see [Reproducing](docs/experiments.md#reproducing).

## Notes

- Upstream RF-LEGO is pinned to commit `31aa2b2` as a dependency; its code is not copied here. Upstream is GPL-3.0, so choose a compatible license before publishing this repository.
- Our trained models stand in for the authors' model, which was not released; state this in every result.
- Results come from synthetic and radar-like simulated frames, not recorded radar data.
