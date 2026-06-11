"""
Training Pipeline
==================
Trains all models in sequence: TemporalTransformer → CausalGNN → WorldModel
Uses a shared historical dataset of societal indicators.
"""
from __future__ import annotations
import os
import math
import time
import json
import logging
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    # General
    output_dir: str = "./checkpoints"
    seed: int = 42
    device: str = "auto"

    # Data
    data_path: str = "./data/processed/societal_indicators.pt"
    val_split: float = 0.1
    test_split: float = 0.05

    # Training
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    grad_clip: float = 1.0
    mixed_precision: bool = True

    # Model selection
    train_temporal: bool = True
    train_gnn: bool = True
    train_world_model: bool = True

    # Logging
    log_every: int = 50
    save_every: int = 10
    eval_every: int = 5

    # Early stopping
    patience: int = 15


class CosineWarmupScheduler:
    """Linear warmup then cosine annealing."""

    def __init__(self, optimizer, warmup_steps: int, total_steps: int):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self._step = 0
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]

    def step(self):
        self._step += 1
        if self._step <= self.warmup_steps:
            scale = self._step / self.warmup_steps
        else:
            progress = (self._step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            scale = 0.5 * (1 + math.cos(math.pi * progress))
        for g, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            g["lr"] = base_lr * scale

    @property
    def last_lr(self):
        return self.optimizer.param_groups[0]["lr"]


class SyntheticHistoricalDataset:
    """
    Generates synthetic historical data for training when real data
    isn't available. Produces plausible time-series of societal indicators.
    """

    def __init__(self, n_samples: int = 5000, seq_len: int = 100, n_dims: int = 6, seed: int = 42):
        torch.manual_seed(seed)
        self.n_samples = n_samples
        self.seq_len = seq_len
        self.n_dims = n_dims
        self._generate()

    def _generate(self):
        # Base growth trends per dimension (normalized 0-100)
        trends = torch.tensor([0.025, 0.045, 0.018, 0.012, 0.010, -0.012])
        starts = torch.tensor([8.0, 3.0, 12.0, 16.0, 15.0, 85.0])

        time_series = []
        interventions = []
        targets = []
        years = []

        for _ in range(self.n_samples):
            t = torch.linspace(0, self.seq_len - 1, self.seq_len)
            # Generate trajectory with random shocks
            series = torch.zeros(self.seq_len, self.n_dims)
            for d in range(self.n_dims):
                base = starts[d] * torch.exp(trends[d] * t)
                noise = torch.randn(self.seq_len) * 2.0
                series[:, d] = (base + noise).clamp(0, 100)

            year_seq = torch.arange(1900, 1900 + self.seq_len).float()

            # Random intervention
            int_type = torch.randint(0, 8, (1,)).item()
            int_year_idx = torch.randint(20, 80, (1,)).item()
            magnitude = torch.rand(1).item() * 2 - 1  # [-1, 1]

            time_series.append(series)
            years.append(year_seq)
            interventions.append(torch.tensor([int_type, int_year_idx, magnitude]))

            # Target: counterfactual at horizon
            horizon_idx = min(int_year_idx + 50, self.seq_len - 1)
            target = series[horizon_idx] * (1 + magnitude * 0.3)
            targets.append(target.clamp(0, 100))

        self.X = torch.stack(time_series)          # (N, T, D)
        self.years = torch.stack(years)            # (N, T)
        self.interventions = torch.stack(interventions)  # (N, 3)
        self.y = torch.stack(targets)              # (N, D)

    def to_tensor_dataset(self):
        return TensorDataset(self.X, self.years, self.interventions, self.y)


def train_temporal_transformer(config: TrainingConfig):
    """Train the Temporal Transformer model."""
    from ml.models.temporal_transformer import build_temporal_transformer, TemporalTransformerConfig

    logger.info("=== Training Temporal Transformer ===")
    device = torch.device(
        config.device if config.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    # Dataset
    dataset_obj = SyntheticHistoricalDataset(n_samples=4000, seq_len=100)
    dataset = dataset_obj.to_tensor_dataset()
    n_val = int(len(dataset) * config.val_split)
    n_test = int(len(dataset) * config.test_split)
    n_train = len(dataset) - n_val - n_test
    train_ds, val_ds, _ = random_split(dataset, [n_train, n_val, n_test])

    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, num_workers=0)

    # Model
    model_config = TemporalTransformerConfig(n_layers=6, d_model=128)  # lighter for training
    model = build_temporal_transformer().to(device)
    logger.info(f"Parameters: {model.count_parameters():,}")

    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    total_steps = config.epochs * len(train_loader)
    scheduler = CosineWarmupScheduler(optimizer, config.warmup_steps, total_steps)
    criterion = nn.MSELoss()
    scaler = torch.cuda.amp.GradScaler() if config.mixed_precision and device.type == "cuda" else None

    best_val_loss = float("inf")
    patience_counter = 0
    history = []

    for epoch in range(config.epochs):
        model.train()
        train_losses = []
        t0 = time.time()

        for step, (X, yr, intervention, y) in enumerate(train_loader):
            X, yr, y = X.to(device), yr.to(device), y.to(device)
            int_type = intervention[:, 0].long().to(device)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=(scaler is not None)):
                out = model(X, yr.long(), int_type)
                # Use first n_dim outputs from forecast as target
                pred = out["forecast"][:, 0, :]  # (B, n_dims) — first forecast step
                loss = criterion(pred, y)

            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                optimizer.step()

            scheduler.step()
            train_losses.append(loss.item())

        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for X, yr, intervention, y in val_loader:
                X, yr, y = X.to(device), yr.to(device), y.to(device)
                int_type = intervention[:, 0].long().to(device)
                out = model(X, yr.long(), int_type)
                pred = out["forecast"][:, 0, :]
                val_losses.append(criterion(pred, y).item())

        train_loss = sum(train_losses) / len(train_losses)
        val_loss = sum(val_losses) / len(val_losses)
        elapsed = time.time() - t0

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if epoch % 5 == 0:
            logger.info(
                f"Epoch {epoch:3d}/{config.epochs} | "
                f"train={train_loss:.4f} val={val_loss:.4f} | "
                f"lr={scheduler.last_lr:.2e} | {elapsed:.1f}s"
            )

        # Save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            Path(config.output_dir).mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), f"{config.output_dir}/temporal_transformer_best.pt")
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    # Save history
    with open(f"{config.output_dir}/temporal_transformer_history.json", "w") as f:
        json.dump(history, f, indent=2)

    logger.info(f"Best val loss: {best_val_loss:.4f}")
    return model


def main():
    config = TrainingConfig(epochs=50, batch_size=32, output_dir="./checkpoints")
    if config.train_temporal:
        train_temporal_transformer(config)
    logger.info("Training complete.")


if __name__ == "__main__":
    main()
