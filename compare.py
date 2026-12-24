"""Confronta gli esperimenti in results/metrics/: tabella Markdown e curve ROC/PR sul test set.

Uso:
    python compare.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from src import plots

RESULTS = Path(__file__).resolve().parent / "results"


def load_reports(directory: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(directory.glob("*.json"))]


def markdown_table(reports: list[dict]) -> str:
    lines = [
        "| Esperimento | Parametri | Epoca migliore / totali | ROC-AUC train | ROC-AUC test "
        "| PR-AUC test | F1 test | S/√B test | Z Asimov test | S | B |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(reports, key=lambda r: -r["metrics"]["test"]["pr_auc"]):
        train, test, tr = r["metrics"]["train"], r["metrics"]["test"], r["training"]
        sig = test["significance"]
        z, z_asimov = ("n/d" if v is None else f"{v:.2f}" for v in (sig["z"], sig["z_asimov"]))
        lines.append(
            f"| {r['name']} | {r['n_parameters']} | {tr['best_epoch']} / {tr['epochs_run']} "
            f"| {train['roc_auc']:.4f} | {test['roc_auc']:.4f} | {test['pr_auc']:.4f} "
            f"| {test['f1']:.4f} | {z} | {z_asimov} | {sig['s']} | {sig['b']} |"
        )
    return "\n".join(lines)


def main() -> None:
    reports = load_reports(RESULTS / "metrics")
    if not reports:
        raise SystemExit("Nessun risultato in results/metrics/: esegui prima main.py.")

    # Metriche su dataset diversi non sono confrontabili: una tabella e un set di figure per dataset.
    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for r in reports:
        by_dataset[r["dataset"]].append(r)

    sections = ["# Confronto esperimenti", "Ordinati per PR-AUC sul test set; soglie scelte sul validation set."]
    for dataset, group in sorted(by_dataset.items()):
        sections += [f"## Dataset: {dataset}", markdown_table(group)]
        curves = {r["name"]: r["test_curves"] for r in group}
        prefix = RESULTS / "figures" / f"compare_{dataset}"
        plots.plot_roc(curves, prefix.with_name(prefix.name + "_roc"))
        plots.plot_roc(curves, prefix.with_name(prefix.name + "_roc_log"), log_x=True)
        plots.plot_pr(curves, prefix.with_name(prefix.name + "_pr"))

    text = "\n\n".join(sections) + "\n"
    output = RESULTS / "comparison.md"
    output.write_text(text, encoding="utf-8")
    print(text)
    print(f"Tabella: {output}\nFigure:  {RESULTS / 'figures'}/compare_*.png|pdf")


if __name__ == "__main__":
    main()
