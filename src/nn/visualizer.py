"""Plots of a saved run as PNG files. The web app draws the same numbers itself."""

from __future__ import annotations

import base64
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draws to files, so no window system is needed

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from experiments.store import RunResult
from src.nn.data_pipeline import SIDE

TRAIN, VAL, TRAIL = "#5b7f3a", "#2f6f9f", "#c2185b"


def training_curves(run: RunResult) -> Figure:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    x = [e.epoch for e in run.epochs]
    panels = [
        ("Loss", [("training", TRAIN, "train_loss"), ("validation", VAL, "val_loss")]),
        ("Accuracy", [("training", TRAIN, "train_accuracy"), ("validation", VAL, "val_accuracy")]),
        ("Learning rate", [("", TRAIN, "learning_rate")]),
        ("Length of the gradient before clipping", [("", TRAIN, "grad_norm")]),
    ]
    for ax, (title, lines) in zip(axes.flat, panels, strict=True):
        for label, colour, name in lines:
            ax.plot(x, [getattr(e, name) for e in run.epochs], color=colour, label=label)
        ax.axvline(run.best_epoch, color=TRAIL, linestyle="--", linewidth=1, label=f"best epoch ({run.best_epoch})")
        ax.set(title=title, xlabel="Epoch")
        ax.legend(frameon=False)
    return fig


def confusion(run: RunResult) -> Figure:
    """Each row adds up to 100%, so the diagonal is the recall of a class."""
    counts = np.array(run.confusion, dtype=float)
    share = 100 * counts / counts.sum(axis=1, keepdims=True).clip(1)
    fig, ax = plt.subplots(figsize=(7.5, 6.5), layout="constrained")
    ax.imshow(share, cmap="Greens", vmin=0, vmax=100)
    ax.set(xlabel="Predicted", ylabel="True", xticks=range(len(run.labels)), yticks=range(len(run.labels)))
    ax.set_xticklabels(run.labels, rotation=45, ha="right")
    ax.set_yticklabels(run.labels)
    for (i, j), value in np.ndenumerate(share):
        if value >= 0.05:
            ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=8, color="white" if value > 50 else "black")
    return fig


def weights(run: RunResult) -> Figure:
    fig, axes = plt.subplots(1, len(run.layers), figsize=(4 * len(run.layers), 3.2), layout="constrained", squeeze=False)
    for ax, layer in zip(axes[0], run.layers, strict=True):
        ax.stairs(layer.histogram, layer.histogram_edges, fill=True, color=TRAIN)
        dead = "" if layer.dead_units is None else f"\n{layer.dead_units} of {layer.units} units never change"
        ax.set(title=f"{layer.name}{dead}", xlabel="Weight", yscale="log")
    return fig


def mistakes(run: RunResult) -> Figure:
    """The wrong answers on the test images that the network was most sure of."""
    fig, axes = plt.subplots(5, 5, figsize=(8, 9), layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax, m in zip(axes.flat, run.mistakes, strict=False):
        pixels = np.frombuffer(base64.b64decode(m.pixels), dtype=np.uint8).reshape(SIDE, SIDE)
        ax.imshow(pixels, cmap="gray_r")
        ax.set_title(f"{run.labels[m.truth]} read as {run.labels[m.predicted]}\n{m.confidence:.0%} sure", fontsize=8)
    return fig


def signal(run: RunResult) -> Figure:
    """Whether the signal fades or grows on its way through the hidden layers."""
    hidden = [layer for layer in run.layers if layer.mean_activation is not None]
    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    ax.bar([h.name for h in hidden], [h.mean_activation or 0.0 for h in hidden], color=TRAIN, width=0.5)
    ax.set(ylabel="Mean size of the output")
    return fig


def descent(run: RunResult) -> Figure:
    land = run.landscape
    losses = np.array(land.losses)
    fig, ax = plt.subplots(figsize=(8, 6.5), layout="constrained")
    levels = np.geomspace(max(losses.min(), 1e-4), losses.max(), 18)
    ax.contourf(land.xs, land.ys, losses, levels=levels, cmap="terrain", norm="log", alpha=0.75, extend="min")
    lines = ax.contour(land.xs, land.ys, losses, levels=levels, colors="#7a5230", linewidths=0.6)
    ax.clabel(lines, fmt="%.2f", fontsize=7)
    path = np.array(land.path)
    ax.plot(path[:, 0], path[:, 1], color=TRAIL, marker="o", markersize=3, linewidth=1.5)
    ax.annotate("start", path[0], color=TRAIL, xytext=(6, 6), textcoords="offset points")
    ax.annotate(f"best, epoch {run.best_epoch}", path[run.best_epoch], color=TRAIL, xytext=(6, -12), textcoords="offset points")
    ax.set(title=f"Validation loss around the path ({land.explained:.0%} of its movement is in this plane)")
    return fig


PLOTS = {
    "training_curves": training_curves,
    "confusion": confusion,
    "weights": weights,
    "mistakes": mistakes,
    "signal": signal,
    "descent": descent,
}


def save_all(run: RunResult, folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, plot in PLOTS.items():
        if name == "signal" and len(run.layers) == 1:
            continue
        fig = plot(run)
        paths.append(folder / f"{name}.png")
        fig.savefig(paths[-1], dpi=110)
        plt.close(fig)
    return paths
