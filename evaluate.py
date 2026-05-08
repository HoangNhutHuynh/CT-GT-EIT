"""
Standalone evaluation script.

Loads a trained checkpoint and reports SSIM, MS-SSIM, MAE, RMSE, and PSNR
on the test split, replicating the metrics in Table 1 of the paper.

Usage:
    python evaluate.py --model eit_gt --checkpoint checkpoints/best_eit_gt.pth
    python evaluate.py --model improved --checkpoint checkpoints/best_improved.pth
"""

import argparse
import os

import numpy as np
import torch
from torch.utils.data import random_split
from torch_geometric.loader import DataLoader
from torchmetrics.image import (
    StructuralSimilarityIndexMeasure,
    MultiScaleStructuralSimilarityIndexMeasure,
)

from eit_gt.config import Config
from eit_gt.dataset import EITDataset
from eit_gt.models import EITGT, GNNBase, GNNImproved, GNNGAT, compute_laplacian_pe
from eit_gt.utils import plot_reconstruction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate EIT-GT checkpoint")
    parser.add_argument("--model", default="eit_gt",
                        choices=["eit_gt", "sage", "improved", "gat"])
    parser.add_argument("--checkpoint", required=True,
                        help="Path to .pth checkpoint file")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--k_pe", type=int, default=16)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=13)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--save_dir", default="results/eval",
                        help="Directory for qualitative output figures")
    parser.add_argument("--n_qualitative", type=int, default=6,
                        help="Number of test samples to visualise")
    return parser.parse_args()


@torch.no_grad()
def run_evaluation(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str,
) -> dict:
    """
    Compute SSIM, MS-SSIM, MAE, RMSE, and PSNR on a DataLoader.

    Returns a dict with keys: ssim, ms_ssim, mae, rmse, psnr
    (each a list of per-sample values).
    """
    ssim_fn    = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    ms_ssim_fn = MultiScaleStructuralSimilarityIndexMeasure(data_range=1.0).to(device)

    all_ssim, all_ms_ssim, all_mae, all_rmse, all_psnr = [], [], [], [], []
    all_preds, all_trues = [], []

    model.eval()
    for batch in loader:
        batch = batch.to(device)
        pred = model(batch)

        # Collect per-sample metrics
        ptr = 0
        for n in torch.bincount(batch.batch).tolist():
            n = int(n)
            p = pred[ptr: ptr + n]
            t = batch.y[ptr: ptr + n]
            ptr += n

            mae  = (p - t).abs().mean().item()
            rmse = torch.sqrt(((p - t) ** 2).mean()).item()
            psnr = 20.0 * np.log10(1.0 / (rmse + 1e-12))

            # Rasterise to square grid for SSIM (best effort)
            h = int(np.sqrt(n))
            if h * h == n:
                p_img = p.view(1, 1, h, h)
                t_img = t.view(1, 1, h, h)
                ssim_val    = ssim_fn(p_img, t_img).item()
                ms_ssim_val = ms_ssim_fn(p_img, t_img).item()
            else:
                ssim_val = ms_ssim_val = float("nan")

            all_mae.append(mae)
            all_rmse.append(rmse)
            all_psnr.append(psnr)
            all_ssim.append(ssim_val)
            all_ms_ssim.append(ms_ssim_val)

        all_preds.append(pred.cpu())
        all_trues.append(batch.y.cpu())

    return {
        "ssim":    all_ssim,
        "ms_ssim": all_ms_ssim,
        "mae":     all_mae,
        "rmse":    all_rmse,
        "psnr":    all_psnr,
    }


def print_summary(metrics: dict) -> None:
    print("\n" + "=" * 60)
    print(f"{'Metric':<12}  {'Mean':>10}  {'Std':>10}")
    print("-" * 60)
    for key, label, fmt in [
        ("ssim",    "SSIM",         ".4f"),
        ("ms_ssim", "MS-SSIM",      ".4f"),
        ("mae",     "MAE",          ".6f"),
        ("rmse",    "RMSE",         ".6f"),
        ("psnr",    "PSNR (dB)",    ".2f"),
    ]:
        vals = [v for v in metrics[key] if not np.isnan(v)]
        mean = float(np.mean(vals))
        std  = float(np.std(vals))
        print(f"{label:<12}  {mean:>10.{fmt[1:]}f}  ±{std:.{fmt[1:]}f}")
    print("=" * 60 + "\n")


def main() -> None:
    args = parse_args()
    Config.from_args(args)
    Config.setup_seed()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device     : {device}")
    print(f"Model      : {args.model}")
    print(f"Checkpoint : {args.checkpoint}")

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------
    dataset = EITDataset(root=args.data_dir)
    n = len(dataset)
    n_val  = int(n * 0.1)
    n_test = int(n * 0.1)
    n_train = n - n_val - n_test

    _, _, test_ds = random_split(
        dataset, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(args.seed),
    )
    print(f"Test set   : {len(test_ds)} samples")

    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    sample = dataset[0]
    node_in_features = sample.x.shape[1]
    num_measurements = sample.u.shape[-1]
    cfg = Config

    if args.model == "eit_gt":
        model = EITGT(
            num_measurements=num_measurements,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            k_pe=args.k_pe,
        )
    elif args.model == "sage":
        model = GNNBase(node_in_features, num_measurements, args.hidden_dim)
    elif args.model == "improved":
        model = GNNImproved(node_in_features, num_measurements,
                            args.hidden_dim, args.num_layers)
    elif args.model == "gat":
        model = GNNGAT(node_in_features, num_measurements,
                       args.hidden_dim // 4, args.num_layers, heads=4)
    else:
        raise ValueError(args.model)

    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters : {total_params:,}")

    # ------------------------------------------------------------------
    # Evaluate
    # ------------------------------------------------------------------
    metrics = run_evaluation(model, test_loader, device)
    print_summary(metrics)

    # ------------------------------------------------------------------
    # Qualitative figures
    # ------------------------------------------------------------------
    if args.n_qualitative > 0:
        os.makedirs(args.save_dir, exist_ok=True)
        model.eval()
        with torch.no_grad():
            for i in range(min(args.n_qualitative, len(test_ds))):
                data = test_ds[i]
                pred = model(data.to(device))
                plot_reconstruction(
                    data,
                    pred,
                    title=f"Test sample {i+1}",
                    save_path=os.path.join(args.save_dir, f"sample_{i+1:02d}.png"),
                )
        print(f"Qualitative figures saved to {args.save_dir}/")


if __name__ == "__main__":
    main()
