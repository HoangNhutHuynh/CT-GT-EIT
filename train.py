"""
Training entry point for EIT-GT and GNN baseline models.

Usage examples:
    # Train EIT-GT (proposed method, default)
    python train.py

    # Train with custom hyperparameters
    python train.py --model eit_gt --epochs 200 --batch_size 32 --lr 1e-3

    # Train a GNN baseline
    python train.py --model improved --hidden_dim 64 --num_layers 4
"""

import argparse
import os
import shutil

import torch
import torch.nn as nn
from torch.utils.data import Subset, random_split
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from eit_gt.config import Config
from eit_gt.dataset import EITDataset
from eit_gt.losses import HybridMSESSIMLoss
from eit_gt.models import EITGT, GNNBase, GNNImproved, GNNGAT, compute_laplacian_pe
from eit_gt.utils import plot_reconstruction, plot_metrics_curve


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train EIT-GT or GNN baseline for lung EIT reconstruction"
    )
    parser.add_argument("--model", default="eit_gt",
                        choices=["eit_gt", "sage", "improved", "gat"],
                        help="Model architecture (default: eit_gt)")
    parser.add_argument("--data_dir", default="data",
                        help="Root data directory containing raw/ sub-folder")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=13)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=0.90,
                        help="MSE weight in hybrid loss (default: 0.90)")
    parser.add_argument("--k_pe", type=int, default=16,
                        help="Laplacian PE dimension (EIT-GT only)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None,
                        help="'cuda' or 'cpu' (auto-detected if omitted)")
    parser.add_argument("--checkpoint_dir", default="checkpoints")
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--no_reprocess", action="store_true",
                        help="Skip dataset reprocessing if processed/ exists")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def build_model(
    model_type: str,
    node_in_features: int,
    num_measurements: int,
    cfg: Config,
    device: str,
) -> nn.Module:
    """Instantiate the requested model and move it to device."""
    if model_type == "eit_gt":
        model = EITGT(
            num_measurements=num_measurements,
            hidden_dim=cfg.HIDDEN_DIM,
            num_layers=cfg.NUM_LAYERS,
            num_heads=cfg.NUM_HEADS,
            k_pe=cfg.K_PE,
        )
    elif model_type == "sage":
        model = GNNBase(
            node_in_features=node_in_features,
            num_measurements=num_measurements,
            hidden_dim=cfg.HIDDEN_DIM,
        )
    elif model_type == "improved":
        model = GNNImproved(
            node_in_features=node_in_features,
            num_measurements=num_measurements,
            hidden_dim=cfg.HIDDEN_DIM,
            num_layers=cfg.NUM_LAYERS,
        )
    elif model_type == "gat":
        model = GNNGAT(
            node_in_features=node_in_features,
            num_measurements=num_measurements,
            hidden_dim=cfg.HIDDEN_DIM // cfg.GAT_HEADS,
            num_layers=cfg.NUM_LAYERS,
            heads=cfg.GAT_HEADS,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {model_type}  |  Trainable parameters: {total_params:,}")
    return model.to(device)


# ---------------------------------------------------------------------------
# Laplacian PE injection (EIT-GT only)
# ---------------------------------------------------------------------------

def attach_laplacian_pe(dataset: EITDataset, k: int, device: str) -> None:
    """
    Pre-compute and cache Laplacian PE for every sample in the dataset.
    PE is stored as ``data.pe`` and is computed once per unique mesh topology.
    """
    print(f"Pre-computing Laplacian PE (k={k}) ...")
    pe_cache: dict = {}

    for i in tqdm(range(len(dataset)), desc="Laplacian PE"):
        data = dataset[i]
        key = data.edge_index.shape[1]  # use edge count as a lightweight cache key
        if key not in pe_cache:
            pe_cache[key] = compute_laplacian_pe(
                data.edge_index.to(device), data.x.shape[0], k
            )
        data.pe = pe_cache[key]

        # Overwrite cached .pt with PE attached
        pt_path = os.path.join(
            dataset.processed_dir, dataset.processed_file_names[i]
        )
        torch.save(data, pt_path)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: str,
    clip_norm: float,
    epoch: int,
    total_epochs: int,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [train]", leave=False)
    for batch in pbar:
        batch = batch.to(device)

        # Skip corrupted batches
        if any(
            torch.isnan(t).any() or torch.isinf(t).any()
            for t in [batch.x, batch.y, batch.u]
        ):
            continue

        optimizer.zero_grad()
        pred = model(batch)
        loss = loss_fn(pred, batch.y)

        if torch.isnan(loss):
            continue

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1
        pbar.set_postfix(loss=f"{loss.item():.5f}")

    return total_loss / n_batches if n_batches > 0 else float("inf")


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: str,
) -> float:
    model.eval()
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        batch = batch.to(device)
        if any(
            torch.isnan(t).any() or torch.isinf(t).any()
            for t in [batch.x, batch.y, batch.u]
        ):
            continue
        pred = model(batch)
        loss = loss_fn(pred, batch.y)
        if not torch.isnan(loss):
            total_loss += loss.item()
            n_batches += 1

    return total_loss / n_batches if n_batches > 0 else float("inf")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    cfg = Config.from_args(args)
    cfg.setup_seed()

    device = cfg.DEVICE
    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)

    print(f"Device : {device}")
    print(f"Model  : {cfg.MODEL_TYPE}")

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------
    processed_dir = os.path.join(cfg.DATA_DIR, "processed")
    if not args.no_reprocess and os.path.exists(processed_dir):
        shutil.rmtree(processed_dir)

    dataset = EITDataset(root=cfg.DATA_DIR)
    if len(dataset) == 0:
        raise RuntimeError(
            f"Dataset is empty. Check that {cfg.DATA_DIR}/raw/ contains "
            "gnn_dataset_*.mat and mesh_info_*.mat files."
        )
    print(f"Dataset: {len(dataset)} samples loaded")

    # Attach Laplacian PE for EIT-GT
    if cfg.MODEL_TYPE == "eit_gt":
        attach_laplacian_pe(dataset, cfg.K_PE, device)

    # Scan-level split: 80 / 10 / 10
    n = len(dataset)
    n_val = int(n * cfg.VALIDATION_SPLIT)
    n_test = int(n * cfg.TEST_SPLIT)
    n_train = n - n_val - n_test

    train_ds, val_ds, test_ds = random_split(
        dataset, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(cfg.SEED),
    )
    print(f"Split  : {n_train} train / {n_val} val / {n_test} test")

    train_loader = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.BATCH_SIZE, shuffle=False)

    # ------------------------------------------------------------------
    # Model, loss, optimiser
    # ------------------------------------------------------------------
    sample = dataset[0]
    node_in_features = sample.x.shape[1]
    num_measurements = sample.u.shape[-1]

    model = build_model(
        cfg.MODEL_TYPE, node_in_features, num_measurements, cfg, device
    )

    loss_fn = HybridMSESSIMLoss(
        alpha=cfg.LOSS_ALPHA,
        data_range=cfg.LOSS_DATA_RANGE,
        device=device,
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=cfg.LR_FACTOR, patience=cfg.LR_PATIENCE
    )

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    best_val_loss = float("inf")
    checkpoint_path = os.path.join(cfg.CHECKPOINT_DIR, f"best_{cfg.MODEL_TYPE}.pth")
    train_losses, val_losses = [], []

    print("\nStarting training ...\n")
    for epoch in range(1, cfg.NUM_EPOCHS + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, loss_fn,
            device, cfg.GRADIENT_CLIP_NORM, epoch, cfg.NUM_EPOCHS,
        )
        val_loss = evaluate(model, val_loader, loss_fn, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        scheduler.step(val_loss)

        improved = val_loss < best_val_loss and val_loss > 0
        marker = " *" if improved else ""
        print(
            f"Epoch {epoch:03d}/{cfg.NUM_EPOCHS}  "
            f"train={train_loss:.5f}  val={val_loss:.5f}{marker}"
        )

        if improved:
            best_val_loss = val_loss
            torch.save(model.state_dict(), checkpoint_path)

        # Save qualitative visualisation every 25 epochs
        if epoch % 25 == 0:
            model.eval()
            with torch.no_grad():
                sample_data = val_ds[0]
                sample_batch = sample_data.to(device)
                pred = model(sample_batch.unsqueeze(0) if hasattr(sample_batch, "unsqueeze") else sample_batch)
            plot_reconstruction(
                sample_data,
                pred,
                title=f"Epoch {epoch}",
                save_path=os.path.join(cfg.RESULTS_DIR, f"epoch_{epoch:03d}.png"),
            )

    print(f"\nTraining complete. Best val loss: {best_val_loss:.5f}")
    print(f"Checkpoint saved to: {checkpoint_path}")

    plot_metrics_curve(
        train_losses, val_losses,
        save_path=os.path.join(cfg.RESULTS_DIR, "loss_curve.png"),
    )


if __name__ == "__main__":
    main()
