"""Training loop manuale, early stopping, checkpoint e riproducibilita'."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm


@dataclass
class TrainResult:
    history: dict[str, list[float]] = field(default_factory=lambda: {"train_loss": [], "val_loss": []})
    best_epoch: int = 0  # le epoche partono da 1
    best_val_loss: float = float("inf")
    stopped_early: bool = False

    @property
    def epochs_run(self) -> int:
        return len(self.history["val_loss"])


def set_seed(seed: int) -> None:
    """Fissa tutti i generatori e richiede algoritmi deterministici."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # richiesto da CUDA deterministico
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # copre anche CUDA e MPS
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> None:
    model.train()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()


@torch.no_grad()
def evaluate_loss(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> float:
    """Loss media per evento, in modalita' eval."""
    model.eval()
    total, count = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        total += criterion(model(x), y).item() * len(y)
        count += len(y)
    return total / count


@torch.no_grad()
def predict_scores(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    """Restituisce sigmoid(logit) per ogni evento, nell'ordine del loader."""
    model.eval()
    logits = torch.cat([model(x.to(device)).cpu() for x, _ in loader])
    return torch.sigmoid(logits.double()).numpy()  # double: evita score saturati a 1 esatto


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    train_eval_loader: DataLoader,
    val_loader: DataLoader,
    cfg: dict,
    pos_weight: float | None,
    device: torch.device,
    checkpoint_path: Path,
    checkpoint_extra: dict | None = None,
) -> TrainResult:
    """Allena `model` in place e salva il checkpoint con la miglior val_loss.

    La train_loss e' ricalcolata a fine epoca in modalita' eval: la media corrente dei batch
    (con dropout attivo e pesi che cambiano) non sarebbe confrontabile con la val_loss.
    """
    weight = None if pos_weight is None else torch.tensor(pos_weight, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg.get("weight_decay", 0.0)
    )
    es = cfg.get("early_stopping", {})
    es_enabled = es.get("enabled", True)
    patience, min_delta = es.get("patience", 10), es.get("min_delta", 0.0)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    result = TrainResult()
    reference, wait = float("inf"), 0  # riferimento per la patience, aggiornato oltre min_delta

    progress = tqdm(range(1, cfg["max_epochs"] + 1), desc="Training", unit="epoca")
    for epoch in progress:
        train_one_epoch(model, train_loader, criterion, optimizer, device)
        train_loss = evaluate_loss(model, train_eval_loader, criterion, device)
        val_loss = evaluate_loss(model, val_loader, criterion, device)
        if not np.isfinite(val_loss):
            raise RuntimeError(f"val_loss non finita all'epoca {epoch}: riduci il learning rate.")
        result.history["train_loss"].append(train_loss)
        result.history["val_loss"].append(val_loss)
        progress.set_postfix(train=f"{train_loss:.4f}", val=f"{val_loss:.4f}")

        if val_loss < result.best_val_loss:
            result.best_val_loss, result.best_epoch = val_loss, epoch
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": val_loss,
                    **(checkpoint_extra or {}),
                },
                checkpoint_path,
            )

        if val_loss < reference - min_delta:
            reference, wait = val_loss, 0
        else:
            wait += 1
            if es_enabled and wait >= patience:
                result.stopped_early = True
                break
    progress.close()

    if cfg.get("restore_best", True):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state"])
    return result
