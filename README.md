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

This study looked at one paper. The next question is whether the same choices are common across learned radar detection:

- **Literature review.** Survey learned detectors and CFAR replacements in radar and RF sensing papers. Record for each how it scales input (min-max, noise-level or none), what it trains on (synthetic peaks, clutter, empty scenes, recorded data), and whether it reports false alarms on empty or cluttered scenes, strong in-front returns, extended targets, or adversarial robustness.
- **Industry review.** Check what deployed and open-source radar stacks do, such as automotive, mmWave sensing kits and open radar toolchains. Do they use learned detection at all, gate it with CFAR, or rely on CFAR alone?
- **Targeted retests.** For a few representative open-source detectors, rerun the cheapest checks from this repository: empty frames with background structure, a strong return in front, and the attack margin against CFAR.

If most papers share min-max scaling and clean synthetic training, these weaknesses are systemic. If not, they are specific to RF-LEGO.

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
