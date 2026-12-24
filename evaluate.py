"""
Step 5 (no training): re-evaluate every finished run's best.pt on the TEST split, on ONE machine.

Adds what the original evaluation lacked:
  * lesion metrics 
      lesion_mae      mean |sigma_hat - sigma| over lesion elements      (slices with a lesion)
      lesion_bias     mean (sigma_hat - sigma) over lesion elements      (> 0: lesion under-recovered)
      lesion_cr       contrast recovery = (mean lung pred - mean lesion pred) / (0.8 - 0.5); 1 = perfect
      lesion_dice     Dice of {sigma < 0.65} on the 128x128 raster inside the body
      lesion_fp       share of non-lesion body pixels predicted < 0.65    (all slices)
      lung_dice       Dice of {sigma < 0.90} (lung + lesion) on the same raster
  * per-slice forward time on this GPU, after warm-up (all runs timed on the same card)
  * (descriptive only: slices of one scan are correlated and there are 2 test scans) Wilcoxon of EIT-GT (BASE and L=4) against every baseline on all metrics
  * mean +- SD over seeds for configs trained with several seeds (run_all.py group "seeds")

Run it while NO training is using the GPU, otherwise the timings are wrong:
    python evaluate.py --gpu 0
Outputs:
    runs16/<run>/eval_extra.csv          per test slice
    results16/table_eval_extra.csv       one row per run
    results16/wilcoxon_extra.csv         paired tests, Holm over metrics within each comparison
    results16/table_seed_summary.csv            mean +- SD over seeds
"""
import argparse
import csv
import json
import os
import re
import time
from types import SimpleNamespace

import numpy as np
import torch
from scipy.stats import wilcoxon
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from analyze import holm
from eitgt import CachedEIT, per_sample_metrics, rasterize
from train import build

LESION, LUNG = 0.5, 0.8
METRICS = ["ssim", "rmse", "mae", "psnr", "lesion_mae", "lesion_bias", "lesion_cr", "lesion_dice", "lesion_fp", "lung_dice"]
HIGHER_BETTER = dict(ssim=True, psnr=True, lesion_cr=True, lesion_dice=True, lung_dice=True,
                     lesion_fp=False, rmse=False, mae=False, lesion_mae=False, lesion_bias=False)
BASES = ["eitgt_L13_H8_d128_k16_mse_a0.90", "eitgt_L4_H8_d128_k16_mse_a0.90"]
OTHERS = ["graph_resnet", "graph_resnet_d304", "graph_unet", "noser"]


def dice(p, t):
    s = p.sum() + t.sum()
    return float(2 * (p & t).sum() / s) if t.any() else float("nan")


@torch.no_grad()
def slice_metrics(pred, data, dr, peak):
    m = {k: float(v) for k, v in per_sample_metrics(pred, data, dr, peak).items()}
    y, e = data.y, pred - data.y
    les, lung = (y - LESION).abs() < 1e-3, (y - LUNG).abs() < 1e-3
    if les.any():
        m["lesion_mae"] = float(e[les].abs().mean())
        m["lesion_bias"] = float(e[les].mean())
        m["lesion_cr"] = float((pred[lung].mean() - pred[les].mean()) / (LUNG - LESION)) if lung.any() else float("nan")
    else:
        m["lesion_mae"] = m["lesion_bias"] = m["lesion_cr"] = float("nan")
    (ip, msk), (it, _) = rasterize(pred, data), rasterize(y, data)
    inside = msk > 0
    m["lesion_dice"] = dice((ip < 0.65) & inside, (it < 0.65) & inside)
    neg = inside & (it >= 0.65)  # false alarms also count on lesion-free slices
    m["lesion_fp"] = float((ip[neg] < 0.65).float().mean())
    m["lung_dice"] = dice((ip < 0.90) & inside, (it < 0.90) & inside)
    return m


def evaluate_run(run_dir, dev, warmup):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    a = SimpleNamespace(**cfg)
    splits = json.load(open(os.path.join(a.cache, "splits.json")))
    norm = json.load(open(os.path.join(a.cache, "norm.json")))
    dr, peak = norm["y_max"] - norm["y_min"], norm["y_max"]
    ds = CachedEIT(a.cache, splits["test"], a.k)
    model = build(a, cfg["n_meas"])
    if model is not None:
        model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location=dev))
        model.to(dev).eval()
        head = model.head.forward

        def head_fp32(h):  # bf16 steps near sigma = 1 are ~0.0025, which would dominate MAE
            with torch.autocast(dev.type, enabled=False):
                return head(h.float())
        model.head.forward = head_fp32
    amp = dev.type == "cuda" and not cfg.get("no_amp", False)
    rows, loader = [], DataLoader(ds, batch_size=1, shuffle=False)
    for i, data in enumerate(tqdm(loader, desc=os.path.basename(run_dir), leave=False)):
        data = data.to(dev)
        if model is None:
            pred, ms = 1.0 + data.x_raw, float("nan")
        else:
            if i == 0:  # warm-up on the first slice so kernel selection is not timed
                for _ in range(warmup):
                    with torch.autocast(dev.type, torch.bfloat16, enabled=amp):
                        model(data)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            with torch.autocast(dev.type, torch.bfloat16, enabled=amp):
                pred = model(data)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            ms = (time.perf_counter() - t0) * 1000
            pred = pred.float()
        name = ds.names[i]
        rows.append(dict(name=name, scan=int(name[1:4]), ms=ms, **slice_metrics(pred, data, dr, peak)))
    keys = ["name", "scan", "ms"] + METRICS
    with open(os.path.join(run_dir, "eval_extra.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    return rows, cfg


def summarize(rows):
    out = {}
    for k in METRICS:
        v = np.array([r[k] for r in rows], float)
        v = v[~np.isnan(v)]
        out[k] = (v.mean(), v.std(ddof=1), len(v))
    ms = np.array([r["ms"] for r in rows], float)
    out["ms_median"] = float(np.nanmedian(ms)) if np.isfinite(ms).any() else float("nan")
    return out


def compare(a_rows, b_rows):
    """Paired Wilcoxon per metric over slices where both are defined; Holm over metrics."""
    b = {r["name"]: r for r in b_rows}
    res = []
    for k in METRICS:
        pairs = [(r[k], b[r["name"]][k], r["scan"]) for r in a_rows
                 if r["name"] in b and np.isfinite(r[k]) and np.isfinite(b[r["name"]][k])]
        x, y, sc = (np.array(z) for z in zip(*pairs))
        d = x - y
        p = wilcoxon(x, y).pvalue if np.any(d != 0) else 1.0
        per_scan = "; ".join(f"scan {s}: {d[sc == s].mean():+.4g}" for s in np.unique(sc))
        better = np.median(np.abs(x) - np.abs(y)) if k == "lesion_bias" else np.median(d)
        res.append(dict(metric=k, n=len(d), mean_a=x.mean(), mean_b=y.mean(), median_diff=np.median(d), p=p,
                        mean_diff_per_scan=per_scan,
                        a_better=bool((better > 0) == HIGHER_BETTER[k]) if better != 0 else None))
    for r, ph in zip(res, holm(np.array([r["p"] for r in res]))):
        r["p_holm"] = ph
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="runs16")
    ap.add_argument("--out", default="results16")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"

    runs = sorted(d for d in os.listdir(a.runs_dir)
                  if os.path.exists(os.path.join(a.runs_dir, d, "summary.json")))
    all_rows, cfgs = {}, {}
    for r in tqdm(runs, desc="runs"):
        all_rows[r], cfgs[r] = evaluate_run(os.path.join(a.runs_dir, r), dev, a.warmup)

    table = []
    for r in runs:
        s = summarize(all_rows[r])
        row = dict(run=r, n_params=json.load(open(os.path.join(a.runs_dir, r, "summary.json"))).get("n_params"),
                   infer_ms_median=round(s["ms_median"], 2), gpu=gpu_name)
        for k in METRICS:
            row[k] = f"{s[k][0]:.4f} ± {s[k][1]:.4f}"
        row["n_lesion_slices"] = s["lesion_mae"][2]
        table.append(row)
    with open(os.path.join(a.out, "table_eval_extra.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)

    stats = []
    for base in BASES:
        for other in OTHERS + [b for b in BASES if b != base]:
            if base in all_rows and other in all_rows:
                stats += [dict(comparison=f"{base} vs {other}", **r) for r in compare(all_rows[base], all_rows[other])]
    if stats:
        with open(os.path.join(a.out, "wilcoxon_extra.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, list(stats[0]))
            w.writeheader()
            w.writerows(stats)

    groups = {}
    for r in runs:
        groups.setdefault(re.sub(r"_s\d+$", "", r), []).append(r)
    seeds = []
    for g, members in sorted(groups.items()):
        if len(members) < 2:
            continue
        row = dict(config=g, n_seeds=len(members), runs=" ".join(members))
        for k in METRICS:
            v = np.array([summarize(all_rows[m])[k][0] for m in members])
            row[k] = f"{v.mean():.4f} ± {v.std(ddof=1):.4f}"
        seeds.append(row)
    if seeds:
        with open(os.path.join(a.out, "table_seed_summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, list(seeds[0]))
            w.writeheader()
            w.writerows(seeds)

    print(f"timed on {gpu_name}")
    for row in table:
        print(row["run"], "| ssim", row["ssim"], "| lesion_mae", row["lesion_mae"], "| lesion_dice", row["lesion_dice"],
              "| ms", row["infer_ms_median"])
    print("written:", ", ".join(f for f in ("table_eval_extra.csv", "wilcoxon_extra.csv", "table_seed_summary.csv")
                                if os.path.exists(os.path.join(a.out, f))))


if __name__ == "__main__":
    main()
