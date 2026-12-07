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

## Layout

| Path | Contents |
|---|---|
| [`docs/research-summary.md`](docs/research-summary.md) | One-page summary, figures and conclusions |
| [`docs/experiments.md`](docs/experiments.md) | Design, commands and numbers for every step |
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

To rerun any experiment, see the commands in [`docs/experiments.md`](docs/experiments.md).

## Notes

- Upstream RF-LEGO is pinned to commit `31aa2b2` as a dependency; its code is not copied here. Upstream is GPL-3.0, so choose a compatible license before publishing this repository.
- Our trained models stand in for the authors' model, which was not released; state this in every result.
- Results come from synthetic and radar-like simulated frames, not recorded radar data.
