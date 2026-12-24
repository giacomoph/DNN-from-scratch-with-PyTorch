"""Figure in stile paper scientifico (CERN/LHCb), salvate in PNG a 300 DPI e PDF vettoriale."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # nessun display richiesto (Codespaces, CI)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.ticker import MaxNLocator

# Okabe-Ito, colorblind-safe. Le curve si distinguono sempre anche per tratto, mai solo per colore.
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
LINESTYLES = ["-", "--", "-.", (0, (1, 1.2))]
BACKGROUND_COLOR, SIGNAL_COLOR = COLORS[0], COLORS[1]
GRAY = "0.45"

STYLE = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],  # entrambi inclusi in Matplotlib
    "mathtext.fontset": "stix",
    "font.size": 13,
    "axes.labelsize": 15,
    "axes.linewidth": 1.0,
    "axes.axisbelow": True,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "legend.frameon": False,
    "lines.linewidth": 1.8,
    "figure.figsize": (6.4, 4.8),
    "pdf.fonttype": 42,  # testo modificabile nei file vettoriali
    "ps.fonttype": 42,
}


def _new_axes():
    fig, ax = plt.subplots(layout="constrained")
    ax.minorticks_on()
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.tick_params(which="major", length=6)
    ax.tick_params(which="minor", length=3)
    ax.grid(True, which="major", color="0.9", linewidth=0.5)
    return fig, ax


def _save(fig, path: Path, formats: tuple[str, ...] = ("png", "pdf")) -> list[Path]:
    """Salva `path` (senza estensione) in ogni formato; "eps" e' supportato ma senza trasparenze."""
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = []
    for ext in formats:
        out = path.with_name(f"{path.name}.{ext}")
        # Senza data di creazione lo stesso risultato produce lo stesso file (diff git puliti).
        metadata = {"CreationDate": None} if ext == "pdf" else None
        fig.savefig(out, dpi=300, metadata=metadata)
        saved.append(out)
    plt.close(fig)
    return saved


def _line_style(i: int) -> dict:
    """Combinazione colore/tratto unica per le prime 16 curve."""
    n = len(COLORS)
    return {"color": COLORS[i % n], "linestyle": LINESTYLES[(i + i // n) % n]}


@plt.rc_context(STYLE)
def plot_loss(
    history: dict[str, list[float]], best_epoch: int, stopped_early: bool, path: Path
) -> list[Path]:
    """Curve di loss; le linee verticali segnano epoca migliore e arresto."""
    fig, ax = _new_axes()
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], label="Training", **_line_style(0))
    ax.plot(epochs, history["val_loss"], label="Validation", **_line_style(1))
    ax.axvline(best_epoch, color="0.2", lw=1.1, ls="--", label=f"Best epoch ({best_epoch})")
    if stopped_early:
        ax.axvline(epochs[-1], color=GRAY, lw=1.1, ls=":", label=f"Early stopping ({epochs[-1]})")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set(xlabel="Epoch", ylabel="Weighted BCE loss")
    ax.legend()
    return _save(fig, path)


@plt.rc_context(STYLE)
def plot_roc(curves: dict[str, dict], path: Path, log_x: bool = False) -> list[Path]:
    """ROC comparativa; `curves` mappa etichetta -> output di metrics.compute_curves."""
    fig, ax = _new_axes()
    for i, (label, c) in enumerate(curves.items()):
        ax.plot(
            c["roc"]["fpr"], c["roc"]["tpr"], label=f"{label} (AUC = {c['roc_auc']:.4f})", **_line_style(i)
        )
    # Sotto 1/N_fondo la FPR non e' misurabile con il campione disponibile.
    x_min = 1 / max(c["n_background"] for c in curves.values()) if log_x else 0.0
    diagonal = np.geomspace(x_min, 1, 200) if log_x else np.array([0.0, 1.0])
    ax.plot(diagonal, diagonal, color=GRAY, lw=1, ls=":", label="Random classifier")
    if log_x:
        ax.set_xscale("log")
    ax.set(xlim=(x_min, 1), ylim=(0, 1.02))
    ax.set(xlabel="Background efficiency (FPR)", ylabel="Signal efficiency (TPR)")
    ax.legend(loc="upper left" if log_x else "lower right")
    return _save(fig, path)


@plt.rc_context(STYLE)
def plot_pr(curves: dict[str, dict], path: Path) -> list[Path]:
    """Precision-Recall comparativa, con la prevalenza del segnale come riferimento."""
    fig, ax = _new_axes()
    for i, (label, c) in enumerate(curves.items()):
        ax.plot(
            c["pr"]["recall"], c["pr"]["precision"], label=f"{label} (AP = {c['pr_auc']:.4f})", **_line_style(i)
        )
    c = next(iter(curves.values()))
    prevalence = c["n_signal"] / (c["n_signal"] + c["n_background"])
    ax.axhline(prevalence, color=GRAY, lw=1, ls=":", label=f"Random classifier ({prevalence:.3g})")
    ax.set(xlim=(0, 1), ylim=(0, 1.02))
    ax.set(xlabel="Recall (signal efficiency)", ylabel="Precision (signal purity)")
    ax.legend(loc="best")
    return _save(fig, path)


@plt.rc_context(STYLE)
def plot_score_distribution(
    y_train: np.ndarray,
    s_train: np.ndarray,
    y_test: np.ndarray,
    s_test: np.ndarray,
    path: Path,
    bins: int = 30,
) -> list[Path]:
    """Overtraining check: train (barre) e test (punti) per classe, normalizzati ad area unitaria.

    Punti sistematicamente fuori dalle barre rispetto agli errori poissoniani indicano overfitting.
    """
    fig, ax = _new_axes()
    edges = np.linspace(0, 1, bins + 1)
    centers, width = (edges[:-1] + edges[1:]) / 2, edges[1] - edges[0]
    positive = []
    classes = [(0, "Background", BACKGROUND_COLOR, "o"), (1, "Signal", SIGNAL_COLOR, "s")]
    for label, name, color, marker in classes:
        n_train = np.histogram(s_train[y_train == label], edges)[0]
        n_test = np.histogram(s_test[y_test == label], edges)[0]
        density = n_train / (n_train.sum() * width)
        ax.stairs(
            density, edges, fill=True, fc=to_rgba(color, 0.3), ec=color, lw=1.2, label=f"{name} (train)"
        )

        full = n_test > 0
        norm = n_test.sum() * width
        ax.errorbar(
            centers[full],
            n_test[full] / norm,
            yerr=np.sqrt(n_test[full]) / norm,  # errore poissoniano sui conteggi, poi normalizzato
            fmt=marker,
            color=color,
            markersize=5,
            markeredgecolor="white",
            markeredgewidth=0.5,
            elinewidth=1.2,
            capsize=2,
            label=f"{name} (test)",
        )
        positive += [density[density > 0], n_test[full] / norm]
    values = np.concatenate(positive)
    ax.set_yscale("log")
    ax.set(xlim=(0, 1), ylim=(values.min() * 0.3, values.max() * 12))  # spazio per la legenda
    ax.set(xlabel="Classifier score", ylabel=r"$(1/N)\,\mathrm{d}N/\mathrm{d}(\mathrm{score})$")
    ax.legend(loc="upper center", ncols=2)
    return _save(fig, path)
