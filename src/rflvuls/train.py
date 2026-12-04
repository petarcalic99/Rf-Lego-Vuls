"""Train the paper-matched RF-LEGO detector with the upstream trainer.

Paper Section 4: 30k synthetic frames, 80/20 split, BCE loss, AdamW (lr 1e-3,
weight decay 0.01), batch 512, dropout 0.2, about 0.4M parameters (2 layers).
Epochs are not stated in the paper; 100 follows the upstream README.
The learning-rate schedule is upstream's DetectorTrainerConfig default.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import rflvuls
from rflvuls.recipes import RECIPES, model_input, training_frames

from rflego import BaseTrainer, DetectorConfig, DetectorModel  # noqa: E402
from rflego.config import DetectorTrainerConfig  # noqa: E402
from rflego.utils import get_device  # noqa: E402

MODEL_KW = dict(num_layers=2, hidden_dim=256, order=256, dropout=0.2)


class FrameDataset(Dataset):
    def __init__(self, x: np.ndarray, labels: np.ndarray) -> None:
        self.x = torch.from_numpy(x)
        self.labels = torch.from_numpy(labels)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {"x": self.x[i], "labels": self.labels[i]}


class DetectorTrainer(BaseTrainer):
    """Upstream README loss, with a deterministic checkpoint folder name."""

    run_name = "run"

    def compute_loss(self, batch):
        x = batch["x"].to(self.device)
        labels = batch["labels"].to(self.device)
        logits = self.model(x.permute(1, 0))  # model expects (L, B)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.permute(1, 0), labels)
        return loss, {"loss": loss.item()}

    def _generate_checkpoint_name(self) -> str:
        return self.run_name


def build_model(seed: int) -> DetectorModel:
    torch.manual_seed(seed)  # upstream seeds only after the model is built
    return DetectorModel(DetectorConfig(**MODEL_KW))


def load_model(run_dir: Path, device: str = "cpu") -> DetectorModel:
    model = DetectorModel(DetectorConfig(**MODEL_KW))
    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True, help="model seed (init, shuffling, dropout)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--n-frames", type=int, default=30_000)
    ap.add_argument("--data-seed", type=int, default=1000, help="same dataset for every model seed")
    ap.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    ap.add_argument("--recipe", choices=sorted(RECIPES), default="paper",
                    help="training data and input scaling (Step 3 fixes: widths, noise)")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: runs/ for the paper recipe, runs/<recipe>/ otherwise")
    args = ap.parse_args()
    if args.out is None:
        args.out = Path("runs") if args.recipe == "paper" else Path("runs") / args.recipe

    device = str(get_device(None if args.device == "auto" else args.device))
    frames = training_frames(args.recipe, args.n_frames, seed=args.data_seed)
    x = model_input(args.recipe, frames)
    n_train = int(0.8 * len(frames))
    train_ds = FrameDataset(x[:n_train], frames.labels[:n_train])
    val_ds = FrameDataset(x[n_train:], frames.labels[n_train:])

    run_dir = args.out / f"seed{args.seed}"
    cfg = DetectorTrainerConfig(
        epochs=args.epochs, device=device, seed=args.seed, num_workers=0,
        save_dir=args.out, log_dir=run_dir / "logs",
    )
    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size)

    DetectorTrainer.run_name = f"seed{args.seed}"
    trainer = DetectorTrainer(build_model(args.seed), cfg, train_loader, val_loader)
    t0 = time.time()
    trainer.fit()
    meta = {
        "seed": args.seed, "recipe": args.recipe, "recipe_settings": RECIPES[args.recipe],
        "epochs": args.epochs, "n_frames": args.n_frames,
        "data_seed": args.data_seed, "device": device, "model": MODEL_KW,
        "upstream_commit": rflvuls.UPSTREAM_COMMIT, "torch": torch.__version__,
        "best_val_loss": trainer.best_val_loss, "train_seconds": round(time.time() - t0, 1),
    }
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
