"""Fig. 4c-f (error per slice), Fig. 5f (images for each loss weight) and a CT overview figure.

    pip install nibabel scikit-image
    python make_supp_figures.py                    # all three figures
    python make_supp_figures.py --only slices      # one of: ct, slices, alpha

Run it in the project folder. "ct" needs three files of scan 4 (Zenodo 3757476), as .nii or .nii.gz:
    CT_nii/ct_scans/coronacases_org_004.nii  CT_nii/lung_mask/coronacases_004.nii  CT_nii/infection_mask/coronacases_004.nii
or give the folder that holds ct_scans, lung_mask and infection_mask with --ct_dir.
"alpha" runs six networks on three slices (seconds on a GPU). Figures go to results16/.
"""
import argparse
import csv
import json
import os
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

OUT, RUNS = "results16", "runs16"
SCAN = 4
CT_SLICES = (80, 120, 131)                             # slices of scan 4 in the CT figure
ALPHA_SLICES = ("s008_0059", "s004_0092", "s008_0084")  # the slices of the example figure in the paper
ALPHAS = ("0.75", "0.80", "0.85", "0.90", "0.95", "1.00")
# relative conductivity 0.5 to 1.05: dark blue inclusion, blue lung, pale background; lightness rises steadily
CMAP = LinearSegmentedColormap.from_list("sigma", [(0, "#0B2A55"), (.27, "#2E6095"), (.545, "#7DAFD4"), (.73, "#B5D3E8"),
                                                   (.91, "#EAF2F8"), (1, "#FFFFFF")]).with_extremes(bad="w")
RED, BLUE, ORANGE, YELLOW = "#C00000", "#1F5FA8", "#D9731A", "#C9A400"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "w", "savefig.dpi": 400})


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches="tight", facecolor="w")
    plt.close(fig)
    print("written:", path)


def letter(fig, x, y, s):
    fig.text(x, y, s, fontsize=10, fontweight="bold")


def raster(values, rast):
    rast = np.asarray(rast).reshape(128, 128)
    return np.where(rast >= 0, np.asarray(values)[np.clip(rast, 0, None)], np.nan)


def tight(a, mask, pad=2):
    r, c = np.where(mask.any(1))[0], np.where(mask.any(0))[0]
    a.set_xlim(c[0] - pad, c[-1] + pad)
    a.set_ylim(r[-1] + pad, r[0] - pad)
    a.axis("off")


# ------------------------------------------------------------------ CT -> labels -> contours -> conductivity
def nii(folder, sub, name):
    import nibabel as nib
    for ext in (".nii", ".nii.gz"):
        p = os.path.join(folder, sub, name + ext)
        if os.path.isfile(p):
            f = nib.load(p)
            return np.rot90(np.asarray(f.dataobj)), [float(z) for z in f.header.get_zooms()[:3]]
    raise SystemExit(f"not found: {os.path.join(folder, sub, name)}.nii(.gz); see --ct_dir")


def fig_ct(ct_dir):
    import scipy.io as sio
    import torch
    from matplotlib.colors import ListedColormap
    from skimage.draw import polygon
    ct, zoom = nii(ct_dir, "ct_scans", f"coronacases_org_{SCAN:03d}")
    lung, _ = nii(ct_dir, "lung_mask", f"coronacases_{SCAN:03d}")
    inf, _ = nii(ct_dir, "infection_mask", f"coronacases_{SCAN:03d}")
    dx, dy, dz = zoom                                  # x runs along columns and y along rows after rot90
    print(f"scan {SCAN}: {ct.shape}, voxel {dx:.3f} x {dy:.3f} x {dz:.3f} mm")
    json.dump(dict(scan=SCAN, shape=list(ct.shape), voxel_mm=[dx, dy, dz]), open(os.path.join(OUT, "ct_scan4_voxel.json"), "w"))

    S = sio.loadmat(f"Covid/scan_{SCAN - 1:03d}_all_slices.mat")
    poly = lambda c: np.asarray(c, float).reshape(-1, 2) if c.size >= 6 else None
    T, A, B = ([poly(c) for c in S[f"all_{k}_boundaries"].ravel()] for k in ("thorax", "rlung", "llung"))
    I = [[poly(p) for p in c.ravel()] if c.dtype == object else [poly(c)] for c in S["all_infection_boundaries"].ravel()]
    if len(T) != ct.shape[2]:
        raise SystemExit(f"{ct.shape[2]} CT slices but {len(T)} contour slices: this is not the scan of the paper")

    def fill(ps):
        m = np.zeros(ct.shape[:2], bool)
        for p in ps:
            if p is not None:
                m[polygon(p[:, 1], p[:, 0], m.shape)] = True
        return m

    body = np.stack([fill([t]) for t in T], 2)
    k = CT_SLICES[1] - 1                                # paper slices count from 1
    a, b = fill([A[k], B[k]]), lung[..., k] > 0
    dice = 2 * (a & b).sum() / (a.sum() + b.sum())
    print(f"check: overlap of CT lung labels and stored contours in slice {k + 1}: {dice:.3f}")
    if dice < 0.95:
        raise SystemExit("the CT does not line up with the stored contours; no figure drawn")

    lo, hi = (-1350, 150) if ct.min() < -500 else np.percentile(ct[body], [1, 99])  # lung window if the file is in HU
    show = np.where(body, np.clip((ct - lo) / (hi - lo), 0, 1), np.nan)             # white outside the body
    gray = plt.get_cmap("gray").with_extremes(bad="w")

    fig = plt.figure(figsize=(7.0, 7.6))
    r0, c0 = (int(v) for v in np.argwhere(body[..., k]).mean(0))
    views = [("Axial", show[..., k], dy / dx, body[..., k]), ("Coronal", show[r0].T[::-1], dz / dx, body[r0].T[::-1]),
             ("Sagittal", show[:, c0].T[::-1], dz / dy, body[:, c0].T[::-1])]
    for j, (t, im, asp, m) in enumerate(views):
        ax = fig.add_axes([0.05 + j * 0.31, 0.72, 0.29, 0.22])
        ax.imshow(im, cmap=gray, vmin=0, vmax=1, aspect=asp)
        tight(ax, m)
        ax.set_title(t)
    names = ["CT", "Labels", "Contours", "Conductivity map"]
    for i, s in enumerate(CT_SLICES):
        z, y0 = s - 1, 0.47 - i * 0.205
        axs = [fig.add_axes([0.05 + j * 0.225, y0, 0.215, 0.18]) for j in range(4)]
        for ax in axs[:3]:
            ax.imshow(show[..., z], cmap=gray, vmin=0, vmax=1, aspect=dy / dx)
            tight(ax, body[..., z])
        for m, c in ((lung[..., z] > 0, BLUE), (inf[..., z] > 0, ORANGE)):
            axs[1].imshow(np.where(m, 1.0, np.nan), cmap=ListedColormap([c]), alpha=0.75, aspect=dy / dx)
        for ps, c in (([T[z]], YELLOW), ([A[z], B[z]], BLUE), (I[z], ORANGE)):
            for p in ps:
                if p is not None:
                    axs[2].plot(*np.vstack([p, p[:1]]).T, color=c, lw=0.9)
        f = f"cache16/s{SCAN:03d}_{s:04d}.pt"
        d = torch.load(f, weights_only=False)
        im = raster(d.y.numpy(), d.rast.numpy())
        h = axs[3].imshow(im, cmap=CMAP, vmin=0.5, vmax=1.05, aspect=dy / dx)
        axs[3].contour(~np.isnan(im), [0.5], colors="0.3", linewidths=0.6)
        tight(axs[3], ~np.isnan(im), 1)
        axs[0].text(-0.06, 0.5, f"slice {s}", rotation=90, transform=axs[0].transAxes, ha="center", va="center")
        if i == 0:
            for ax, t in zip(axs, names):
                ax.set_title(t)
    cb = fig.colorbar(h, cax=fig.add_axes([0.955, 0.2, 0.012, 0.3]), ticks=[0.5, 0.8, 1.0])
    cb.set_label("Relative conductivity")
    letter(fig, 0.02, 0.955, "a")
    letter(fig, 0.02, 0.665, "b")
    save(fig, "figS1_ct.png")


# ------------------------------------------------------------------ error per slice
def per_slice(run):
    p = os.path.join(RUNS, run, "eval_extra.csv")
    return {r["name"]: r for r in csv.DictReader(open(p))}


def fig_slices():
    groups = [("One-step image", ["noser"], "k", "-"),
              ("Graph-ResNet-PE", [f"graph_resnet_d304_PE{s}" for s in ("", "_s1", "_s2")], BLUE, "--"),
              ("EIT-GT (proposed)", [f"eitgt_L4_H8_d128_k16_mse_a0.90{s}" for s in ("", "_s1", "_s2")], RED, "-")]
    data = [[per_slice(r) for r in rs] for _, rs, _, _ in groups]
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 3.9), sharex="col", sharey="row")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.11, wspace=0.05, hspace=0.12)
    for j, scan in enumerate((4, 8)):
        names = [n for n in data[0][0] if n.startswith(f"s{scan:03d}_")]
        z = np.array([int(n[5:]) for n in names])
        x = np.arange(z.min(), z.max() + 1)
        for i, (m, lab) in enumerate((("rmse", "RMSE"), ("ssim", "SSIM"))):
            for (t, rs, c, ls), D in zip(groups, data):
                V = np.full((len(rs), len(x)), np.nan)     # gaps stay empty
                for q, d in enumerate(D):
                    V[q, z - x[0]] = [float(d[n][m]) for n in names]
                axs[i, j].plot(x, V.mean(0), color=c, ls=ls, lw=0.9, marker=".", ms=1.2, label=t)  # the dot keeps isolated slices visible
                if len(rs) > 1:
                    axs[i, j].fill_between(x, V.min(0), V.max(0), color=c, alpha=0.2, lw=0)
                print(f"scan {scan} {m} {t}: mean {np.nanmean(V):.4f}")
            axs[i, j].grid(axis="y", color="0.9", lw=0.6)
            axs[i, 0].set_ylabel(lab)
        inc = z[[data[0][0][n]["lesion_dice"] not in ("", "nan") for n in names]]
        axs[0, j].plot(inc, np.full(len(inc), 0.03), "|", color="0.45", ms=4, transform=axs[0, j].get_xaxis_transform(), label="Slice with an inclusion")
        axs[1, j].set_xlabel("Slice (base to apex)")
        axs[0, j].set_title(f"Test scan {scan}")
    h, l = axs[0, 0].get_legend_handles_labels()
    leg = fig.legend(h, l, loc="upper center", ncols=4, bbox_to_anchor=(0.53, 1.0))
    leg.get_texts()[2].set_color(RED)
    for s, (x0, y0) in zip("cdef", ((0.015, 0.915), (0.515, 0.915), (0.015, 0.49), (0.515, 0.49))):
        letter(fig, x0, y0, s)
    save(fig, "fig4_per_slice.png")


# ------------------------------------------------------------------ images for each loss weight
def fig_alpha():
    import torch
    from torch_geometric.loader import DataLoader
    from eitgt import CachedEIT
    from train import build
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    slices = list(DataLoader(CachedEIT("cache16", list(ALPHA_SLICES), 16), batch_size=1))
    ims = {}
    with torch.no_grad():
        for al in ALPHAS:
            run = os.path.join(RUNS, f"eitgt_L13_H8_d128_k16_mse_a{al}")
            cfg = SimpleNamespace(**json.load(open(os.path.join(run, "config.json"))))
            net = build(cfg, cfg.n_meas)
            net.load_state_dict(torch.load(os.path.join(run, "best.pt"), map_location="cpu", weights_only=True))
            net.to(dev).eval()
            stored = {r["name"]: float(r["rmse"]) for r in csv.DictReader(open(os.path.join(run, "per_sample.csv")))}
            for n, d in zip(ALPHA_SLICES, slices):
                p, y = net(d.to(dev)).float().cpu().numpy(), d.y.cpu().numpy()
                e = float(np.sqrt(((p - y) ** 2).mean()))
                assert abs(e - stored[n]) < 2e-3, f"alpha {al}, {n}: RMSE {e:.4f}, stored {stored[n]:.4f}"
                ims[al, n] = raster(p, d.rast.cpu().numpy()), e
    fig, axs = plt.subplots(3, 7, figsize=(7.0, 2.75))
    fig.subplots_adjust(left=0.065, right=0.92, top=0.9, bottom=0.01, wspace=0.04, hspace=0.22)
    for i, (n, d) in enumerate(zip(ALPHA_SLICES, slices)):
        tr = raster(d.y.cpu().numpy(), d.rast.cpu().numpy())
        m, t0 = ~np.isnan(tr), np.nan_to_num(tr, nan=1.0)
        for j in range(7):
            ax = axs[i, j]
            im, e = (tr, None) if j == 0 else ims[ALPHAS[j - 1], n]
            h = ax.imshow(im, cmap=CMAP, vmin=0.5, vmax=1.05, interpolation="nearest")
            ax.contour(m, [0.5], colors="0.3", linewidths=0.6)
            if j:
                ax.contour(t0 < 0.9, [0.5], colors="0.1", linewidths=0.4)
            ax.contour(t0 < 0.65, [0.5], colors="r", linewidths=0.5)
            tight(ax, m)
            if i == 0:
                ax.set_title("Truth" if j == 0 else rf"$\alpha$ = {ALPHAS[j - 1]}", pad=3)
            if j:
                ax.text(0.5, -0.02, f"{e:.4f}", transform=ax.transAxes, ha="center", va="top")
        axs[i, 0].text(-0.15, 0.5, f"scan {int(n[1:4])}\nslice {int(n[5:])}", rotation=90, transform=axs[i, 0].transAxes, ha="center", va="center")
    axs[2, 0].text(0.5, -0.02, "RMSE:", transform=axs[2, 0].transAxes, ha="center", va="top")
    cb = fig.colorbar(h, cax=fig.add_axes([0.935, 0.2, 0.012, 0.6]), ticks=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    cb.set_label("Relative conductivity")
    letter(fig, 0.0, 0.95, "f")
    save(fig, "fig5_images.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["ct", "slices", "alpha"])
    ap.add_argument("--ct_dir", default="CT_nii")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.only in (None, "slices"):
        fig_slices()
    if a.only in (None, "alpha"):
        fig_alpha()
    if a.only in (None, "ct"):
        fig_ct(a.ct_dir)
