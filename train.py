"""
Step 2: train one configuration, pick the best epoch on VALIDATION, evaluate once on TEST.

Writes to --out:
    config.json        every hyper-parameter + parameter count
    history.csv        epoch, train_loss, val_loss, val_rmse, val_ssim, lr, seconds
    best.pt            weights of the best validation epoch
    per_sample.csv     test metrics for every slice (input to the Wilcoxon test)
    summary.json       test mean / sd of each metric; written last = "run finished"

Examples:
    python train.py --out runs/eitgt_L13 --gpu 0
    python train.py --model graph_resnet --out runs/graph_resnet --gpu 1
    python train.py --model noser --out runs/noser          # NOSER image itself, no training
"""
import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from eitgt import EITGT, CachedEIT, GraphResNet, GraphUNetEIT, HybridLoss, per_sample_metrics

METRICS = ("ssim", "rmse", "mae", "psnr")


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="eitgt", choices=["eitgt", "graph_resnet", "graph_unet", "noser"])
    ap.add_argument("--layers", type=int, default=13, help="L (EIT-GT blocks / Graph-ResNet layers)")
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--k", type=int, default=16, help="Laplacian PE dimension")
    ap.add_argument("--no_noser", action="store_true", help="drop the NOSER input stream")
    ap.add_argument("--no_pe", action="store_true", help="drop the Laplacian PE input stream")
    ap.add_argument("--base_pe", action="store_true", help="give the Laplacian PE to graph_resnet as well")
    ap.add_argument("--pix", default="mse", choices=["mse", "l1"])
    ap.add_argument("--alpha", type=float, default=0.90, help="pixel weight; 1.0 = no SSIM term")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15, help="early stopping on validation loss")
    ap.add_argument("--bs", type=int, default=1, help="slices per forward pass (1 = no padding, flash attention)")
    ap.add_argument("--accum", type=int, default=4, help="gradient accumulation; effective batch = bs * accum")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=3, help="epochs of linear LR warm-up, then cosine")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no_amp", action="store_true", help="disable bf16 autocast")
    ap.add_argument("--tqdm_pos", type=int, default=0, help="bar row when two runs share a console")
    ap.add_argument("--max_batches", type=int, default=0, help="debug: stop each epoch after N batches")
    return ap.parse_args(argv)


def build(a, n_meas):
    if a.model == "eitgt":
        return EITGT(n_meas, a.hidden, a.layers, a.heads, a.k, not a.no_noser, not a.no_pe)
    if a.model == "graph_resnet":
        return GraphResNet(n_meas, a.hidden, a.layers, k=a.k if getattr(a, "base_pe", False) else 0)
    if a.model == "graph_unet":
        return GraphUNetEIT(n_meas, a.hidden)
    return None  # noser


def _atomic_save(obj, path):
    """Write to a temp file then rename, so a power cut never leaves a half-written checkpoint."""
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def run_epoch(model, loader, a, dev, loss_fn, opt=None, sched=None, desc=""):
    train = opt is not None
    model.train(train)
    tot, n, rows = 0.0, 0, []
    if train:
        opt.zero_grad(set_to_none=True)
    bar = tqdm(loader, desc=desc, leave=False, position=2 * a.tqdm_pos + 1, dynamic_ncols=True)
    for i, data in enumerate(bar):
        if a.max_batches and i >= a.max_batches:
            break
        data = data.to(dev)
        t0 = time.perf_counter()
        with torch.set_grad_enabled(train), torch.autocast(dev.type, torch.bfloat16, enabled=a.amp):
            pred = model(data)
        if not train and dev.type == "cuda":
            torch.cuda.synchronize(dev)  # forward-pass latency per slice
        ms = (time.perf_counter() - t0) * 1000 / data.num_graphs
        pred = pred.float()
        loss = loss_fn(pred, data)
        if not torch.isfinite(loss):
            bad = [loader.dataset.names[j] for j in data.idx.tolist()]
            raise FloatingPointError(f"non-finite loss at batch {i}, slices {bad} ({desc})")
        if train:
            (loss / a.accum).backward()
            if (i + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
        else:
            rows.append(per_sample_metrics(pred, data, loss_fn.dr, a.peak) | eval_extras(pred, data, ms))
        tot += loss.item() * data.num_graphs
        n += data.num_graphs
        bar.set_postfix(loss=f"{tot / n:.4g}")
    return tot / max(n, 1), rows


HIST_EDGES = np.linspace(-0.6, 0.6, 121)  # 0.01-wide bins of sigma_hat - sigma_true
CLASSES = {"background": 1.0, "lung": 0.8, "lesion": 0.5}


def eval_extras(pred, data, ms):
    """Slice ids, per-slice forward time, and residual histograms per tissue class."""
    e = (pred - data.y).float().clamp(-0.6, 0.6 - 1e-6)  # out-of-range residuals land in the end bins
    out = {"idx": data.idx, "ms": torch.full((data.num_graphs,), ms)}
    for c, v in CLASSES.items():
        m = (data.y - v).abs() < 1e-3
        out["hist_" + c] = torch.histc(e[m], bins=len(HIST_EDGES) - 1, min=-0.6, max=0.6)[None]
    return out


def collect(rows):
    return {k: torch.cat([r[k].float().cpu() for r in rows]).numpy() for k in rows[0]}


def evaluate_noser(loader, a, loss_fn, dev):
    """Reference row: NOSER difference image placed on the background, sigma = 1 + d_sigma."""
    rows = []
    for data in loader:
        data = data.to(dev)
        pred = 1.0 + data.x_raw
        rows.append(per_sample_metrics(pred, data, loss_fn.dr, a.peak) | eval_extras(pred, data, 0.0))
    return rows


def main(argv=None):
    a = get_args(argv)
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
    a.amp = dev.type == "cuda" and not a.no_amp

    splits = json.load(open(os.path.join(a.cache, "splits.json")))
    norm = json.load(open(os.path.join(a.cache, "norm.json")))
    a.peak, data_range = norm["y_max"], norm["y_max"] - norm["y_min"]
    ds = {s: CachedEIT(a.cache, splits[s], a.k) for s in ("train", "val", "test")}
    dl = {s: DataLoader(d, batch_size=a.bs, shuffle=(s == "train"), num_workers=a.workers,
                        persistent_workers=a.workers > 0) for s, d in ds.items()}
    loss_fn = HybridLoss(a.alpha, a.pix, data_range)
    n_meas = ds["train"][0].u.shape[1]

    model = build(a, n_meas)
    cfg = vars(a) | {"n_meas": n_meas, "data_range": data_range, "device": str(dev),
                     "n_train": len(ds["train"]), "n_val": len(ds["val"]), "n_test": len(ds["test"]),
                     "split_scans": splits["scans"],
                     "n_params": sum(p.numel() for p in model.parameters()) if model else 0}
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)

    if model is None:
        rows = evaluate_noser(dl["test"], a, loss_fn, dev)
        epochs_run, best_epoch, train_time = 0, 0, 0.0
    else:
        model.to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        steps = (len(dl["train"]) if not a.max_batches else min(a.max_batches, len(dl["train"]))) // a.accum
        warm, total = max(1, a.warmup * steps), a.epochs * steps
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                                  0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
        best, best_epoch, bad, start, elapsed = float("inf"), 0, 0, 1, 0.0
        last = os.path.join(a.out, "last.pt")
        hpath = os.path.join(a.out, "history.csv")
        if os.path.exists(last):  # resume after a crash / power loss
            ck = torch.load(last, map_location=dev, weights_only=False)
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
            torch.set_rng_state(ck["rng"].cpu())  # map_location moved it to the GPU
            best, best_epoch, bad, elapsed, start = ck["best"], ck["best_epoch"], ck["bad"], ck["elapsed"], ck["epoch"] + 1
            with open(hpath) as f:  # drop history rows written after the checkpoint
                keep = [r for r in csv.reader(f) if r and (r[0] == "epoch" or int(r[0]) < start)]
            with open(hpath, "w", newline="") as f:
                csv.writer(f).writerows(keep)
            print(f"resumed from epoch {ck['epoch']}")
        else:
            with open(hpath, "w", newline="") as f:
                csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "val_rmse", "val_ssim", "lr", "seconds"])
        hist = open(hpath, "a", newline="")
        hw = csv.writer(hist)
        ep, t0 = start - 1, time.time()
        stop = bad >= a.patience  # early-stopped right before the crash: go straight to test
        ebar = tqdm(range(start, start if stop else a.epochs + 1), desc=os.path.basename(a.out.rstrip("/\\")), initial=start - 1,
                    total=a.epochs, position=2 * a.tqdm_pos, dynamic_ncols=True)
        for ep in ebar:
            te = time.time()
            tr_loss, _ = run_epoch(model, dl["train"], a, dev, loss_fn, opt, sched, "train")
            with torch.no_grad():
                va_loss, vrows = run_epoch(model, dl["val"], a, dev, loss_fn, desc="val")
            v = collect(vrows)
            hw.writerow([ep, tr_loss, va_loss, v["rmse"].mean(), v["ssim"].mean(), opt.param_groups[0]["lr"],
                         round(time.time() - te, 1)])
            hist.flush()
            ebar.set_postfix(tr=f"{tr_loss:.4g}", va=f"{va_loss:.4g}", ssim=f"{v['ssim'].mean():.3f}")
            if va_loss < best:
                best, best_epoch, bad = va_loss, ep, 0
                _atomic_save(model.state_dict(), os.path.join(a.out, "best.pt"))
            else:
                bad += 1
            stop = bad >= a.patience
            _atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                              rng=torch.get_rng_state(), epoch=ep, best=best, best_epoch=best_epoch, bad=bad,
                              elapsed=elapsed + time.time() - t0), last)
            if stop:
                break
        hist.close()
        epochs_run, train_time = ep, elapsed + time.time() - t0
        model.load_state_dict(torch.load(os.path.join(a.out, "best.pt"), map_location=dev))
        with torch.no_grad():
            _, rows = run_epoch(model, dl["test"], a, dev, loss_fn, desc="test")

    t = collect(rows)
    names = [ds["test"].names[i] for i in t["idx"].astype(int)]
    with open(os.path.join(a.out, "per_sample.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "scan"] + list(METRICS))
        for j, n in enumerate(names):
            w.writerow([n, n[1:4].lstrip("0")] + [f"{t[m][j]:.6g}" for m in METRICS])
    summ = {m: {"mean": float(t[m].mean()), "sd": float(t[m].std(ddof=1)) if len(names) > 1 else 0.0}
            for m in METRICS}
    with open(os.path.join(a.out, "residual_hist.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bin_center"] + list(CLASSES))
        hs = [t["hist_" + c].sum(0) for c in CLASSES]
        for j, centre in enumerate((HIST_EDGES[:-1] + HIST_EDGES[1:]) / 2):
            w.writerow([f"{centre:.3f}"] + [int(h[j]) for h in hs])
    if model is not None:
        summ["infer_ms"] = {"median": float(np.median(t["ms"])), "mean": float(t["ms"].mean())}
    summ |= {"n_test": len(names), "best_epoch": best_epoch, "epochs_run": epochs_run,
             "train_hours": round(train_time / 3600, 3), "n_params": cfg["n_params"]}
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
