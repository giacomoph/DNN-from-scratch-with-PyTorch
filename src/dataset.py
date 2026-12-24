"""Caricamento dati, split stratificato, scaling senza leakage e DataLoader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class DataBundle:
    """Tutto cio' che serve a training e valutazione."""

    name: str
    loaders: dict[str, DataLoader]  # "train" (con shuffle), "val", "test"
    train_eval_loader: DataLoader  # train set in ordine fisso, per la sola valutazione
    labels: dict[str, np.ndarray]
    scaler: StandardScaler
    feature_names: list[str]
    pos_weight: float  # N_fondo / N_segnale, calcolato sul solo train set

    @property
    def input_dim(self) -> int:
        return len(self.feature_names)


def make_synthetic(
    n_samples: int = 20000,
    n_features: int = 20,
    n_informative: int = 8,
    signal_fraction: float = 0.05,
    class_sep: float = 0.8,
    label_noise: float = 0.01,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Genera un dataset sbilanciato (classe 1 = segnale, minoritaria)."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=min(4, n_features - n_informative),
        n_clusters_per_class=2,
        weights=[1.0 - signal_fraction],
        class_sep=class_sep,
        flip_y=label_noise,
        random_state=seed,
    )
    return pd.DataFrame(X, columns=[f"x{i}" for i in range(n_features)]), y


def load_csv(
    path: str | Path,
    target: str | int,
    header: bool = True,
    drop_columns: list | None = None,
    drop_duplicates: bool = True,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Legge un CSV numerico con target binario {0, 1}."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset non trovato: {path}. Vedi data/README.md per scaricarlo, "
            "oppure usa --synthetic per il dataset generato."
        )
    df = pd.read_csv(path, header=0 if header else None)
    if target not in df.columns:
        raise ValueError(f"Colonna target {target!r} assente in {path}: {list(df.columns)}")
    # Prima si scartano le colonne, poi i duplicati: righe che differiscono solo per una colonna
    # esclusa (es. Time) sarebbero identiche per il modello e potrebbero finire in split diversi.
    df = df.drop(columns=drop_columns or [])
    if drop_duplicates:
        df = df.drop_duplicates(ignore_index=True)

    X = df.drop(columns=target)
    X.columns = X.columns.astype(str)
    if X.isna().any().any() or df[target].isna().any():
        raise ValueError(f"{path} contiene valori mancanti: gestiscili prima del training.")
    y = df[target].to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError(f"Il target deve contenere esattamente 0 e 1, trovati: {np.unique(y)[:10]}")
    return X, y.astype(int)


def load_data(cfg: dict, synthetic: bool = False) -> tuple[str, pd.DataFrame, np.ndarray]:
    """Restituisce (nome dataset, feature, target) a partire dalla sezione `data` del config."""
    if synthetic:
        X, y = make_synthetic(**cfg.get("synthetic", {}), seed=cfg.get("split_seed", 42))
        return "synthetic", X, y
    X, y = load_csv(
        cfg["path"],
        cfg["target"],
        header=cfg.get("header", True),
        drop_columns=cfg.get("drop_columns"),
        drop_duplicates=cfg.get("drop_duplicates", True),
    )
    return Path(cfg["path"]).stem, X, y


def stratified_split(
    X: np.ndarray, y: np.ndarray, val_size: float, test_size: float, seed: int
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Split Train/Val/Test stratificato; le frazioni sono riferite al dataset totale."""
    if val_size <= 0 or test_size <= 0 or val_size + test_size >= 1:
        raise ValueError("Servono val_size > 0, test_size > 0 e val_size + test_size < 1.")
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=val_size / (1 - test_size), stratify=y_rest, random_state=seed
    )
    return {"train": (X_train, y_train), "val": (X_val, y_val), "test": (X_test, y_test)}


def compute_pos_weight(y_train: np.ndarray) -> float:
    """N_negativi / N_positivi, da passare a BCEWithLogitsLoss."""
    n_pos = int(np.sum(y_train == 1))
    if n_pos == 0:
        raise ValueError("Nessun evento di segnale nel train set.")
    return float(np.sum(y_train == 0) / n_pos)


def prepare_data(cfg: dict, batch_size: int, seed: int, synthetic: bool = False) -> DataBundle:
    """Pipeline completa: load -> split -> scaling -> TensorDataset -> DataLoader."""
    name, X, y = load_data(cfg, synthetic)
    splits = stratified_split(
        X.to_numpy(dtype=np.float64),
        y,
        cfg.get("val_size", 0.2),
        cfg.get("test_size", 0.2),
        cfg.get("split_seed", 42),
    )

    # Media e deviazione standard vengono SOLO dal train set: val e test sono solo trasformati.
    scaler = StandardScaler().fit(splits["train"][0])

    datasets = {
        split: TensorDataset(
            torch.as_tensor(scaler.transform(X_s), dtype=torch.float32),
            torch.as_tensor(y_s, dtype=torch.float32),
        )
        for split, (X_s, y_s) in splits.items()
    }

    # Con un ultimo batch di un solo evento BatchNorm1d andrebbe in errore in training.
    drop_last = len(datasets["train"]) % batch_size == 1
    generator = torch.Generator().manual_seed(seed)
    loaders = {
        "train": DataLoader(
            datasets["train"], batch_size, shuffle=True, generator=generator, drop_last=drop_last
        ),
        "val": DataLoader(datasets["val"], batch_size=4096),
        "test": DataLoader(datasets["test"], batch_size=4096),
    }
    return DataBundle(
        name=name,
        loaders=loaders,
        train_eval_loader=DataLoader(datasets["train"], batch_size=4096),
        labels={split: y_s for split, (_, y_s) in splits.items()},
        scaler=scaler,
        feature_names=list(X.columns),
        pos_weight=compute_pos_weight(splits["train"][1]),
    )
