"""Time detector training steps on each available device and check they agree.

Run this first on a new machine: it prints seconds per batch and the estimated
time per epoch and per 100-epoch run, and verifies that the GPU (MPS or CUDA)
forward pass matches the CPU one.
"""

from __future__ import annotations

import argparse
import time

import torch

import rflvuls  # noqa: F401  (sets the MPS fallback before torch work)
from rflvuls.train import build_model

BATCHES_PER_EPOCH = 47  # 24k training frames / batch 512


def time_device(device: str, steps: int) -> tuple[float, torch.Tensor]:
    model = build_model(0).to(device)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.01)
    g = torch.Generator().manual_seed(0)
    x = torch.rand(128, 512, generator=g)
    y = (torch.rand(128, 512, generator=g) < 0.03).float()
    model.eval()
    with torch.no_grad():
        ref = model(x[:, :8].to(device)).cpu()
    model.train()
    x, y = x.to(device), y.to(device)
    times = []
    for _ in range(steps + 1):  # first step is warm-up
        t = time.perf_counter()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    return sum(times[1:]) / steps, ref


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=5)
    args = ap.parse_args()

    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")

    print(f"torch {torch.__version__}, CPU threads {torch.get_num_threads()}")
    ref_cpu = None
    for d in devices:
        sec, ref = time_device(d, args.steps)
        if ref_cpu is None:
            ref_cpu = ref
        diff = (ref - ref_cpu).abs().max().item()
        epoch_min = sec * BATCHES_PER_EPOCH / 60
        print(
            f"{d:5s}: {sec:.2f} s/batch, ~{epoch_min:.1f} min/epoch, "
            f"~{epoch_min * 100 / 60:.1f} h per 100 epochs, max |diff vs cpu| = {diff:.2e}"
        )


if __name__ == "__main__":
    main()
