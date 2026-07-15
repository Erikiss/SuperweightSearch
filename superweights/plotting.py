"""Matplotlib figures for detection, ablation and selective training.

Colors follow a validated, colorblind-safe categorical palette (fixed slot
order — series are never recolored when arms are added/removed), with
recessive chart chrome: hairline y-grid, no top/right spines, text in ink
colors rather than series colors.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt

# Validated categorical palette (light surface), fixed order — do not cycle.
SERIES = [
    "#2a78d6",  # 1 blue
    "#008300",  # 2 green
    "#e87ba4",  # 3 magenta  (low contrast on light -> always direct-label)
    "#eda100",  # 4 yellow   (low contrast on light -> always direct-label)
    "#1baf7a",  # 5 aqua
    "#eb6834",  # 6 orange
    "#4a3aa7",  # 7 violet
    "#e34948",  # 8 red
]
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"
CRITICAL = "#d03b3b"  # status color: reserved for "model collapsed" annotations


def apply_style() -> None:
    """Set recessive, consistent chart chrome for all figures."""
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.labelcolor": INK_2,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "font.size": 10,
        "legend.frameon": False,
        "figure.dpi": 110,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
    })


def plot_detection(extremes: Dict[int, "LayerExtremes"], super_weights=(),
                   title: str = "") -> plt.Figure:
    """The classic detection figure: per-layer max |input| / |output| of every
    mlp.down_proj. Super-weight layers spike by orders of magnitude."""
    layers = sorted(extremes)
    in_peaks = [float(extremes[l].in_max.max()) for l in layers]
    out_peaks = [float(extremes[l].out_max.max()) for l in layers]
    sw_layers = {sw.layer for sw in super_weights}

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, peaks, label in (
        (axes[0], in_peaks, "max |down_proj input|"),
        (axes[1], out_peaks, "max |down_proj output|"),
    ):
        ax.bar(layers, peaks, width=0.72, color=SERIES[0])
        ax.set_xlabel("Layer")
        ax.set_title(label, loc="left")
        ax.margins(x=0.02)
        for l in sw_layers:
            i = layers.index(l)
            ax.annotate(
                f"Layer {l}",
                (l, peaks[i]),
                textcoords="offset points",
                xytext=(0, 4),
                ha="center",
                fontsize=9,
                color=INK,
            )
    if super_weights:
        coords = ",  ".join(
            f"L{sw.layer} [{sw.row}, {sw.col}]" for sw in super_weights
        )
        fig.suptitle(f"{title}  —  super weights: {coords}".strip(" —"), y=1.04,
                     fontsize=11, color=INK, ha="center")
    elif title:
        fig.suptitle(title, y=1.04, fontsize=11, color=INK)
    fig.tight_layout()
    return fig


def plot_super_activation_trace(trace: dict, sw_layer: Optional[int] = None) -> plt.Figure:
    """Signed value of the super-activation channel through the network,
    with the global max-|hidden| envelope for context."""
    n = len(trace["channel_value"])
    x = list(range(n))  # 0 = embeddings, i = after layer i-1
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.plot(x, trace["global_max"], color=MUTED, linewidth=1.2,
            label="max |hidden| (alle Kanäle)")
    ax.plot(x, trace["channel_value"], color=SERIES[0], marker="o",
            label=f"Kanal {trace['channel']} (signiert)")
    ax.axhline(0, color=AXIS, linewidth=1.0)
    if sw_layer is not None:
        ax.axvline(sw_layer + 1, color=GRID, linewidth=1.0)
        ax.annotate(f"nach Super-Weight-Layer {sw_layer}", (sw_layer + 1, 0),
                    textcoords="offset points", xytext=(6, 8), fontsize=9, color=INK_2)
    ax.set_xlabel("Residual-Stream-Position (0 = Embeddings, i = nach Layer i−1)")
    ax.set_ylabel("Aktivierung")
    ax.set_title("Super-Aktivierung: entsteht einmal, bleibt bestehen", loc="left")
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def plot_ablation_bars(labels: Sequence[str], ppls: Sequence[float],
                       title: str = "WikiText-2-Perplexity (log)") -> plt.Figure:
    """Ablation comparison — one measure across variants, single hue, log scale."""
    fig, ax = plt.subplots(figsize=(max(6.5, 1.7 * len(labels)), 3.8))
    xs = range(len(labels))
    ax.bar(xs, ppls, width=0.62, color=SERIES[0])
    ax.set_yscale("log")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, rotation=12, ha="right", color=INK_2)
    ax.set_title(title, loc="left")
    for x, p in zip(xs, ppls):
        ax.annotate(f"{p:,.1f}", (x, p), textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=9, color=INK)
    fig.tight_layout()
    return fig


def plot_scale_sweep(factors: Sequence[float], ppls: Sequence[float],
                     title: str = "Super Weight skalieren") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(list(factors), list(ppls), color=SERIES[0], marker="o")
    ax.set_yscale("log")
    ax.axvline(1.0, color=GRID, linewidth=1.0)
    ax.annotate("Original (×1.0)", (1.0, min(ppls)), textcoords="offset points",
                xytext=(6, 2), fontsize=9, color=INK_2)
    ax.set_xlabel("Skalierungsfaktor λ  (W[row, col] ← λ · Original)")
    ax.set_ylabel("Perplexity (log)")
    ax.set_title(title, loc="left")
    fig.tight_layout()
    return fig


def plot_training_results(
    arms: Dict[str, List[dict]],
    baseline_acc: float,
    random_guess: float,
    metric_label: str = "Zero-Shot-Accuracy (Makro-Ø)",
) -> plt.Figure:
    """The paper's headline figure: accuracy vs. number of trainable
    parameters, one series per strategy.

    ``arms``: strategy name -> list of {"n": int, "acc": float} points.
    Series keep fixed palette slots; every line is direct-labeled at its end
    (two palette slots are low-contrast on light surfaces, so labels are
    mandatory, not decoration).
    """
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    for i, (arm, points) in enumerate(arms.items()):
        points = sorted(points, key=lambda p: p["n"])
        xs = [p["n"] for p in points]
        ys = [p["acc"] for p in points]
        color = SERIES[i % len(SERIES)]
        ax.plot(xs, ys, marker="o", color=color, label=arm)
        ax.annotate(f" {arm}", (xs[-1], ys[-1]), fontsize=9, color=INK,
                    va="center", xytext=(6, 0), textcoords="offset points")
    ax.set_xscale("log")
    ax.axhline(baseline_acc, color=MUTED, linewidth=1.4)
    ax.annotate("Baseline (untrainiert)", (ax.get_xlim()[0], baseline_acc),
                xytext=(4, 4), textcoords="offset points", fontsize=9, color=INK_2)
    ax.axhline(random_guess, color=MUTED, linewidth=1.4, linestyle=(0, (4, 3)))
    ax.annotate("Rate-Niveau", (ax.get_xlim()[0], random_guess),
                xytext=(4, 4), textcoords="offset points", fontsize=9, color=INK_2)
    ax.set_xlabel("Trainierbare Parameter (log)")
    ax.set_ylabel(metric_label)
    ax.set_title("Selektives Training: Wer trainiert wird, entscheidet", loc="left")
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def plot_loss_curves(losses: Dict[str, Sequence[float]],
                     title: str = "Trainings-Loss") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for i, (name, ls) in enumerate(losses.items()):
        ax.plot(range(1, len(ls) + 1), list(ls), color=SERIES[i % len(SERIES)],
                linewidth=1.6, label=name)
        ax.annotate(f" {name}", (len(ls), ls[-1]), fontsize=9, color=INK,
                    va="center", xytext=(4, 0), textcoords="offset points")
    ax.set_xlabel("Schritt")
    ax.set_ylabel("Loss")
    ax.set_title(title, loc="left")
    ax.legend(loc="best")
    fig.tight_layout()
    return fig
