"""Esegue un esperimento: training, valutazione, metriche JSON e figure.

Uso:
    python main.py --config configs/baseline.yaml [--synthetic]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from src import plots
from src.dataset import prepare_data
from src.metrics import (
    best_f1_threshold,
    best_significance_threshold,
    compute_curves,
    compute_metrics,
)
from src.model import DynamicMLP
from src.train import get_device, predict_scores, set_seed, train_model

RESULTS = Path(__file__).resolve().parent / "results"


def run(config_path: Path, synthetic: bool = False) -> dict:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    # Suffisso dedicato: il quick test sintetico non deve sovrascrivere i risultati su dati reali.
    name = config_path.stem + ("_synthetic" if synthetic else "")
    seed, train_cfg = cfg["seed"], cfg["training"]
    set_seed(seed)
    device = get_device()

    data = prepare_data(cfg["data"], train_cfg["batch_size"], seed, synthetic)
    pos_weight = train_cfg.get("pos_weight", "auto")
    if pos_weight == "auto":
        pos_weight = data.pos_weight
    model = DynamicMLP(data.input_dim, **cfg["model"]).to(device)
    counts = {s: {"signal": int(y.sum()), "background": int((y == 0).sum())} for s, y in data.labels.items()}
    print(f"Esperimento: {name} | dataset: {data.name} | device: {device}")
    print(f"Eventi: {counts}")
    print(f"Parametri: {model.n_parameters} | pos_weight: {pos_weight}")

    start = time.perf_counter()
    result = train_model(
        model,
        data.loaders["train"],
        data.train_eval_loader,
        data.loaders["val"],
        train_cfg,
        pos_weight,
        device,
        RESULTS / "checkpoints" / f"{name}.pt",
        checkpoint_extra={
            "input_dim": data.input_dim,
            "model_config": cfg["model"],
            "feature_names": data.feature_names,
            "scaler_mean": data.scaler.mean_.tolist(),
            "scaler_scale": data.scaler.scale_.tolist(),
        },
    )
    print(
        f"Training: {result.epochs_run} epoche in {time.perf_counter() - start:.1f} s | "
        f"migliore: {result.best_epoch} (val_loss = {result.best_val_loss:.4f})"
    )

    scores = {
        "train": predict_scores(model, data.train_eval_loader, device),
        "val": predict_scores(model, data.loaders["val"], device),
        "test": predict_scores(model, data.loaders["test"], device),
    }
    # Le soglie si ottimizzano sul validation set; il test set serve solo per la misura finale.
    min_background = cfg.get("evaluation", {}).get("min_background", 10)
    thresholds = {
        "f1": best_f1_threshold(data.labels["val"], scores["val"]),
        "significance": best_significance_threshold(data.labels["val"], scores["val"], min_background),
    }
    metrics = {
        split: compute_metrics(data.labels[split], s, thresholds["f1"], thresholds["significance"])
        for split, s in scores.items()
    }
    curves = {split: compute_curves(data.labels[split], s) for split, s in scores.items()}

    report = {
        "name": name,
        "dataset": data.name,
        "config": cfg,
        "device": str(device),
        "events": counts,
        "n_parameters": model.n_parameters,
        "pos_weight": pos_weight,
        "training": {
            "best_epoch": result.best_epoch,
            "best_val_loss": result.best_val_loss,
            "epochs_run": result.epochs_run,
            "stopped_early": result.stopped_early,
            "evaluated_weights": "best" if train_cfg.get("restore_best", True) else "last",
        },
        "thresholds": thresholds,
        "metrics": metrics,
        "history": result.history,
        "test_curves": curves["test"],
    }
    metrics_path = RESULTS / "metrics" / f"{name}.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n", encoding="utf-8")

    figures = RESULTS / "figures"
    split_curves = {"Train": curves["train"], "Validation": curves["val"], "Test": curves["test"]}
    plots.plot_loss(result.history, result.best_epoch, result.stopped_early, figures / f"{name}_loss")
    plots.plot_roc(split_curves, figures / f"{name}_roc")
    plots.plot_roc(split_curves, figures / f"{name}_roc_log", log_x=True)
    plots.plot_pr(split_curves, figures / f"{name}_pr")
    plots.plot_score_distribution(
        data.labels["train"], scores["train"], data.labels["test"], scores["test"], figures / f"{name}_scores"
    )

    test = metrics["test"]
    sig = test["significance"]
    z = "n/d (B = 0)" if sig["z"] is None else f"{sig['z']:.2f}"
    print(
        f"Test: ROC-AUC = {test['roc_auc']:.4f} | PR-AUC = {test['pr_auc']:.4f} | F1 = {test['f1']:.4f} | "
        f"S/sqrt(B) = {z} (S = {sig['s']}, B = {sig['b']})"
    )
    print(f"Metriche: {metrics_path}\nFigure:   {figures}/{name}_*.png|pdf")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Esegue un esperimento di tabular-dnn-lab.")
    parser.add_argument("--config", type=Path, required=True, help="es. configs/baseline.yaml")
    parser.add_argument(
        "--synthetic", action="store_true", help="usa il dataset sintetico invece del CSV del config"
    )
    args = parser.parse_args()
    if not args.config.is_file():
        parser.error(f"config non trovato: {args.config}")
    try:
        run(args.config, args.synthetic)
    except FileNotFoundError as exc:
        raise SystemExit(f"Errore: {exc}") from exc


if __name__ == "__main__":
    main()
