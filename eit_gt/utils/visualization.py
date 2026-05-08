"""
Visualisation utilities for EIT conductivity maps on FEM meshes.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as tri
import torch
from torch_geometric.data import Data


def plot_reconstruction(
    data_sample: Data,
    sigma_pred: torch.Tensor,
    title: str = "",
    save_path: str | None = None,
) -> None:
    """
    Side-by-side plot of ground-truth and predicted conductivity maps
    on the FEM triangular mesh.

    Args:
        data_sample:  A single (unbatched) PyG Data object with fields
                      ``nodes`` [N_nodes, 2], ``elems`` [N_elem, 3], ``y`` [N_elem].
        sigma_pred:   Predicted conductivity values, shape [N_elem].
        title:        Suptitle string (e.g. "Epoch 50").
        save_path:    If provided, saves the figure to this path; otherwise
                      calls plt.show().
    """
    nodes = data_sample.nodes.cpu().numpy()
    elems = data_sample.elems.cpu().numpy()
    sigma_true = data_sample.y.cpu().numpy()
    sigma_hat = sigma_pred.detach().cpu().numpy()

    triang = tri.Triangulation(nodes[:, 0], nodes[:, 1], elems)
    vmin = float(min(sigma_true.min(), sigma_hat.min()))
    vmax = float(max(sigma_true.max(), sigma_hat.max()))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, values, label in zip(
        axes, [sigma_true, sigma_hat], ["Ground truth", "Predicted (EIT-GT)"]
    ):
        im = ax.tripcolor(triang, values, cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_title(label, fontsize=13)
        ax.set_aspect("equal")
        ax.axis("off")

    fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02, label="Conductivity (S/m)")
    if title:
        fig.suptitle(title, fontsize=14, y=1.02)

    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def plot_metrics_curve(
    train_losses: list,
    val_losses: list,
    save_path: str | None = None,
) -> None:
    """
    Plot training and validation loss curves.

    Args:
        train_losses: Per-epoch training loss values.
        val_losses:   Per-epoch validation loss values.
        save_path:    If provided, saves figure; otherwise shows interactively.
    """
    epochs = range(1, len(train_losses) + 1)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, train_losses, label="Train loss", linewidth=1.5)
    ax.plot(epochs, val_losses, label="Val loss", linewidth=1.5, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training curve")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
