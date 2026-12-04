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

## Notes

- Upstream RF-LEGO is pinned to commit `31aa2b2` as a dependency; its code is not copied here. Upstream is GPL-3.0, so choose a compatible license before publishing this repository.
- Our trained model stands in for the authors' model, which was not released; state this in every result.
