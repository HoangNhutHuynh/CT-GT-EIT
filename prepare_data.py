"""
Step 1: convert raw EIDORS .mat pairs into a cache of PyG Data objects,
make a scan-level train/val/test split, and write a dataset audit.

Raw layout (as produced by Parallel_make_data_nii.m):
    raw/gnn_dataset_<scan>_<slice>.mat   sigma_true, sigma_initial, voltage_diff, edge_index
    raw/mesh_<scan>_info_<slice>.mat     nodes, elems

Outputs in --out:
    <name>.pt         one Data per slice (x, y, u, edge_index, pe[k_max], rast)
    index.csv         one row per slice
    splits.json       train/val/test slice names (split by SCAN, never by slice)
    norm.json         normalisation statistics from the TRAIN split only
    data_audit.json   dataset facts for the Methods section

Usage:
    python prepare_data.py --raw ..\\eidors_gnn_datasets_2209_16_electrode_256_pig\\raw --out cache16
"""
import argparse
import csv
import json
import os
import random
import re
from multiprocessing import Pool

import h5py
import numpy as np
import scipy.sparse as sp
import torch
from matplotlib.tri import Triangulation
from scipy.sparse.linalg import eigsh
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected
from tqdm import tqdm

R = 128  # raster side used for SSIM (must match eitgt.R)
X_MAX_ABS = 10.0  # |sigma_initial| above this = failed NOSER reconstruction
NAME_RE = re.compile(r"gnn_dataset_(\d+)_(\d+)\.mat$")


def laplacian_pe(edge_index, n, k):
    """First k non-trivial eigenvectors of L = D - A of the element graph."""
    r, c = edge_index
    A = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    L = (sp.diags(np.asarray(A.sum(1)).ravel()) - A).tocsc()
    # shift-invert around a small negative sigma: fast and avoids factorising a singular L
    vals, vecs = eigsh(L, k=k + 1, sigma=-1e-2, which="LM")
    vecs = vecs[:, np.argsort(vals)][:, 1:]
    # canonical sign (largest-magnitude entry positive); training adds random flips anyway
    flip = np.sign(vecs[np.abs(vecs).argmax(0), np.arange(k)])
    return vecs * flip


def raster_index(nodes, elems):
    """Element index for each pixel of an R x R grid on [-1,1]^2 (-1 = outside)."""
    g = (np.arange(R) + 0.5) / R * 2 - 1
    gx, gy = np.meshgrid(g, g)
    finder = Triangulation(nodes[:, 0], nodes[:, 1], elems).get_trifinder()
    return finder(gx.ravel(), gy.ravel()).astype(np.int32)


def process(job):
    raw_dir, out_dir, fname, kmax = job
    scan_s, slc_s = NAME_RE.search(fname).groups()
    scan, slc = int(scan_s), int(slc_s)
    name = f"s{scan:03d}_{slc:04d}"
    with h5py.File(os.path.join(raw_dir, fname), "r") as f:
        y = f["sigma_true"][()].ravel().astype(np.float32)
        x = f["sigma_initial"][()].ravel().astype(np.float32)
        u = f["voltage_diff"][()].ravel().astype(np.float32)
        ei = f["edge_index"][()].astype(np.int64) - 1
    if ei.shape[0] != 2:
        ei = ei.T
    row = dict(name=name, scan=scan, slice=slc, n_elem=len(y), n_meas=len(u),
               has_lung=int(y.std() > 0),
               # NOSER blew up on a few slices (|d_sigma| ~ 1e27 vs < 0.4 elsewhere); such slices are dropped
               valid=int(np.isfinite(x).all() and np.isfinite(u).all() and np.isfinite(y).all()
                         and np.abs(x).max() <= X_MAX_ABS), y_vals=sorted(set(np.round(y.astype(np.float64), 3).tolist())),
               x_min=float(x.min()), x_max=float(x.max()), lung_frac=float((y != 1).mean()),
               x_sum=float(x.sum()), x_sq=float((x.astype(np.float64) ** 2).sum()), u=u.tolist())
    out = os.path.join(out_dir, name + ".pt")
    if os.path.exists(out) or not (row["has_lung"] and row["valid"]):
        return row  # cached already, or a slice that is never used
    with h5py.File(os.path.join(raw_dir, f"mesh_{scan_s}_info_{slc_s}.mat"), "r") as f:
        nodes = f["nodes"][()].astype(np.float64)
        elems = f["elems"][()].astype(np.int64) - 1
    nodes = nodes.T if nodes.shape[0] == 2 else nodes
    elems = elems.T if elems.shape[0] == 3 else elems
    assert len(elems) == len(y), f"{fname}: {len(elems)} elems vs {len(y)} values"
    ei = to_undirected(torch.from_numpy(ei), num_nodes=len(y))  # raw files store one direction only
    pe = laplacian_pe(ei.numpy(), len(y), kmax)
    torch.save(Data(
        x=torch.from_numpy(x).view(-1, 1), y=torch.from_numpy(y),
        u=torch.from_numpy(u).view(1, -1), edge_index=ei,
        pe=torch.from_numpy(pe).half(),
        rast=torch.from_numpy(raster_index(nodes, elems)).view(1, -1),
        scan=scan, slice=slc,
    ), out)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=r"..\eidors_gnn_datasets_2209_16_electrode_256_pig\raw")
    ap.add_argument("--out", default="cache16")
    ap.add_argument("--kmax", type=int, default=64, help="largest PE dimension in the ablation")
    ap.add_argument("--test_frac", type=float, default=0.2, help="fraction of SCANS for test")
    ap.add_argument("--val_frac", type=float, default=0.15, help="fraction of SCANS for validation")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() // 2))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    files = sorted(f for f in os.listdir(a.raw) if NAME_RE.search(f))
    if not files:
        raise SystemExit(f"No gnn_dataset_<scan>_<slice>.mat files in {a.raw}")
    jobs = [(a.raw, a.out, f, a.kmax) for f in files]
    rows, failed = [], []
    with Pool(a.workers) as pool:
        it = pool.imap_unordered(_safe, jobs, chunksize=4)
        for r in tqdm(it, total=len(jobs), desc="prepare"):
            (failed if "error" in r else rows).append(r)
    for r in failed:
        print("[error]", r["file"], r["error"])

    # ---- scan-level split -------------------------------------------------
    used = [r for r in rows if r["has_lung"] and r["valid"]]
    bad = sorted(r["name"] for r in rows if r["has_lung"] and not r["valid"])
    scans = sorted({r["scan"] for r in used})
    random.Random(a.seed).shuffle(scans)
    n_test = max(1, round(a.test_frac * len(scans)))
    n_val = max(1, round(a.val_frac * len(scans)))
    part = {"test": scans[:n_test], "val": scans[n_test:n_test + n_val], "train": scans[n_test + n_val:]}
    assert part["train"], "too few scans for a scan-level split"
    splits = {k: sorted(r["name"] for r in used if r["scan"] in v) for k, v in part.items()}
    splits["scans"] = {k: sorted(v) for k, v in part.items()}
    json.dump(splits, open(os.path.join(a.out, "splits.json"), "w"), indent=1)

    # ---- normalisation from TRAIN only ------------------------------------
    tr = [r for r in used if r["scan"] in part["train"]]
    n = sum(r["n_elem"] for r in tr)
    xm = sum(r["x_sum"] for r in tr) / n
    xs = (sum(r["x_sq"] for r in tr) / n - xm ** 2) ** 0.5
    U = np.array([r["u"] for r in tr])
    yv = sorted({v for r in tr for v in r["y_vals"]})
    norm = dict(x_mean=xm, x_std=xs, u_mean=U.mean(0).tolist(), u_std=(U.std(0) + 1e-12).tolist(),
                y_min=min(yv), y_max=max(yv))
    json.dump(norm, open(os.path.join(a.out, "norm.json"), "w"))

    # ---- index + audit ----------------------------------------------------
    keys = ["name", "scan", "slice", "n_elem", "n_meas", "has_lung", "valid", "lung_frac", "x_min", "x_max"]
    with open(os.path.join(a.out, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["name"]))
    ne = np.array([r["n_elem"] for r in used])
    audit = dict(
        raw_dir=os.path.abspath(a.raw), n_files=len(files), n_failed=len(failed),
        n_slices_used=len(used),
        n_empty_slices_excluded=sum(not r["has_lung"] for r in rows),
        invalid_noser_slices_excluded=bad, noser_abs_limit=X_MAX_ABS,
        n_scans=len(scans), slices_per_scan={s: sum(r["scan"] == s for r in used) for s in sorted(scans)},
        split_scans=splits["scans"], split_slices={k: len(splits[k]) for k in ("train", "val", "test")},
        n_meas=sorted({r["n_meas"] for r in rows}),
        n_elem=dict(min=int(ne.min()), median=float(np.median(ne)), max=int(ne.max())),
        conductivity_values=sorted({v for r in used for v in r["y_vals"]}),
        sigma_initial_range=[min(r["x_min"] for r in used), max(r["x_max"] for r in used)],
        lung_fraction_mean=float(np.mean([r["lung_frac"] for r in used])),
        pe_kmax=a.kmax, raster=R, seed=a.seed,
    )
    json.dump(audit, open(os.path.join(a.out, "data_audit.json"), "w"), indent=1)
    print(json.dumps({k: audit[k] for k in ("n_slices_used", "invalid_noser_slices_excluded", "n_scans", "split_slices")}, indent=1))


def _safe(job):
    try:
        return process(job)
    except Exception as e:  # keep going; failures are listed at the end
        return {"file": job[2], "error": repr(e)}


if __name__ == "__main__":
    main()
