from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def _pyplot():
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    return plt


def plot_avg_error(res: Dict[str, np.ndarray], label: str, color: Optional[str] = None):
    plt = _pyplot()
    accuracy = res.get("mean_accuracy", 1 - res["mean_error"])
    iters = np.arange(len(accuracy))
    plt.plot(iters, accuracy, lw=2.0, label=label, color=color)
    plt.xlabel("Iteration")
    plt.ylabel("Test Accuracy")
    plt.grid(True, linestyle="--", alpha=0.5)


def plot_avg_loss(res: Dict[str, np.ndarray], label: str, color: Optional[str] = None):
    plt = _pyplot()
    iters = np.arange(len(res["mean_loss"]))
    plt.plot(iters, res["mean_loss"], lw=2.0, label=label, color=color)
    plt.xlabel("Iteration")
    plt.ylabel("Test Loss")
    plt.grid(True, linestyle="--", alpha=0.5)


def plot_avg_train_loss(res: Dict[str, np.ndarray], label: str, color: Optional[str] = None):
    plt = _pyplot()
    iters = np.arange(len(res["mean_train_loss"]))
    plt.plot(iters, res["mean_train_loss"], lw=2.0, label=label, color=color)
    plt.xlabel("Iteration")
    plt.ylabel("Single-Sample Training Loss")
    plt.grid(True, linestyle="--", alpha=0.5)


def save_accuracy_plot(results, title: str, output_pdf, colors=None):
    plt = _pyplot()
    plt.figure(figsize=(6, 4))
    for i, (label, res) in enumerate(results):
        color = None if colors is None else colors[i % len(colors)]
        plot_avg_error(res, label=label, color=color)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_pdf, format="pdf")
    plt.close()
