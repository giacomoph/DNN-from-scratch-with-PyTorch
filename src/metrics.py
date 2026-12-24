"""Metriche di classificazione e significativita' statistica in stile HEP."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def significance_scan(
    y_true: np.ndarray, scores: np.ndarray, min_background: int = 10
) -> dict[str, np.ndarray]:
    """Significativita' in funzione del taglio `score >= soglia`.

    Per ogni soglia calcola S e B (eventi di segnale e fondo selezionati) e:
      - z:        S / sqrt(B), valida per S << B
      - z_asimov: sqrt(2 [(S+B) ln(1 + S/B) - S]), corretta anche quando S non e' piccolo

    Dove B < min_background i valori sono NaN: con poco fondo residuo S/sqrt(B) diverge
    e il massimo sarebbe solo una fluttuazione statistica.
    S e B sono i conteggi del campione, non rese attese normalizzate a una luminosita'.
    """
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    order = np.argsort(-scores, kind="stable")
    sorted_scores, sorted_y = scores[order], y_true[order]
    # Ultimo indice di ogni gruppo di score uguali: eventi in parita' passano insieme il taglio.
    last = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1]
    s = np.cumsum(sorted_y == 1)[last].astype(float)
    b = np.cumsum(sorted_y == 0)[last].astype(float)

    z, z_asimov = np.full_like(s, np.nan), np.full_like(s, np.nan)
    ok = b >= max(min_background, 1)
    z[ok] = s[ok] / np.sqrt(b[ok])
    z_asimov[ok] = np.sqrt(
        np.maximum(0.0, 2 * ((s[ok] + b[ok]) * np.log1p(s[ok] / b[ok]) - s[ok]))
    )
    return {"threshold": sorted_scores[last], "s": s, "b": b, "z": z, "z_asimov": z_asimov}


def best_significance_threshold(
    y_true: np.ndarray, scores: np.ndarray, min_background: int = 10
) -> float:
    """Soglia che massimizza S/sqrt(B)."""
    scan = significance_scan(y_true, scores, min_background)
    if np.all(np.isnan(scan["z"])):
        raise ValueError(f"Meno di {min_background} eventi di fondo: abbassa min_background.")
    return float(scan["threshold"][np.nanargmax(scan["z"])])


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Soglia che massimizza F1."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    p, r = precision[:-1], recall[:-1]  # l'ultimo punto (P=1, R=0) non ha soglia
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(thresholds[np.argmax(f1)])


def significance_at(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """S, B e significativita' per un singolo taglio (None se non resta fondo)."""
    selected = np.asarray(scores) >= threshold
    s = int(np.sum(selected & (y_true == 1)))
    b = int(np.sum(selected & (y_true == 0)))
    z = z_asimov = None
    if b > 0:
        z = float(s / np.sqrt(b))
        z_asimov = float(np.sqrt(max(0.0, 2 * ((s + b) * np.log1p(s / b) - s))))
    return {"s": s, "b": b, "z": z, "z_asimov": z_asimov}


def compute_metrics(
    y_true: np.ndarray, scores: np.ndarray, f1_threshold: float, significance_threshold: float
) -> dict:
    """Metriche per uno split. Le soglie vanno scelte altrove (sul validation set)."""
    predicted = np.asarray(scores) >= f1_threshold
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "significance": significance_at(y_true, scores, significance_threshold),
    }


def _thin(n: int, max_points: int) -> np.ndarray:
    """Indici di al piu' ~max_points punti, piu' fitti all'inizio (FPR o recall bassi)."""
    if n <= max_points:
        return np.arange(n)
    linear = np.linspace(0, n - 1, max_points // 2)
    log = np.geomspace(1, n, max_points // 2) - 1
    return np.unique(np.r_[linear, log].round().astype(int))


def compute_curves(y_true: np.ndarray, scores: np.ndarray, max_points: int = 1000) -> dict:
    """Punti delle curve ROC e PR, pronti per JSON e plot."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    precision, recall, _ = precision_recall_curve(y_true, scores, drop_intermediate=True)
    precision, recall = precision[::-1], recall[::-1]  # recall crescente
    i, j = _thin(len(fpr), max_points), _thin(len(recall), max_points)
    return {
        "roc": {"fpr": fpr[i].tolist(), "tpr": tpr[i].tolist()},
        "pr": {"recall": recall[j].tolist(), "precision": precision[j].tolist()},
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "n_signal": int(np.sum(y_true == 1)),
        "n_background": int(np.sum(y_true == 0)),
    }
