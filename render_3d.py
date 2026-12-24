"""3D views of test scan 4: CT anatomy (Fig. 1a-c) and stacked 2D reconstructions (Supplementary Fig. S1).

    pip install pyvista scikit-image
    python render_3d.py            # networks run once; the slice images are kept in results16/pred_scan4.npz
Needs Covid/scan_003_all_slices.mat (contours of scan 4), cache16/ and runs16/. The images are stacks of 2D results.
"""
import glob
import json
import os
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
import scipy.io as sio
import torch
from scipy.ndimage import gaussian_filter
from skimage.draw import polygon
from skimage.measure import marching_cubes
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from eitgt import CachedEIT, R
from train import build

OUT, PRED = "results16", "results16/pred_scan4.npz"
RUNS = dict(unet="graph_unet", resnet="graph_resnet_d304_PE", eitgt="eitgt_L4_H8_d128_k16_mse_a0.90")
NAMES = dict(truth="Truth", onestep="One-step image", unet="Graph U-Net", resnet="Graph-ResNet-PE", eitgt="EIT-GT (proposed)")
LUNG_T, INC_T = 0.90, 0.65  # thresholds of evaluate.py
H = 2.0  # in-plane grid step in CT pixels
pv.OFF_SCREEN = True


@torch.no_grad()
def predict():
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    names = sorted(os.path.basename(f)[:-3] for f in glob.glob("cache16/s004_*.pt"))
    scans = [n for n in names if n in set(json.load(open("cache16/splits.json"))["test"])]
    nets = {}
    for k, r in RUNS.items():
        a = SimpleNamespace(**json.load(open(f"runs16/{r}/config.json")))
        nets[k] = build(a, a.n_meas).to(dev).eval()
        nets[k].load_state_dict(torch.load(f"runs16/{r}/best.pt", map_location=dev, weights_only=True))
    out = {k: [] for k in NAMES}
    for d in tqdm(DataLoader(CachedEIT("cache16", scans, 16), batch_size=1), desc="slices"):
        d = d.to(dev)
        r = d.rast.view(-1).cpu().numpy()
        vals = dict(truth=d.y, onestep=1 + d.x_raw, **{k: n(d) for k, n in nets.items()})
        for k, v in vals.items():
            v = v.float().cpu().numpy()
            out[k].append(np.where(r >= 0, v[np.clip(r, 0, None)], np.nan).reshape(R, R).astype("f4"))
    np.savez_compressed(PRED, slice=[int(n[5:]) for n in scans], **out)


def contours():
    S = sio.loadmat("Covid/scan_003_all_slices.mat")
    poly = lambda c: np.asarray(c, float).reshape(-1, 2) if c.size >= 6 else None
    T, A, B = ([poly(c) for c in S[f"all_{k}_boundaries"].ravel()] for k in ("thorax", "rlung", "llung"))
    inc = [[poly(p) for p in c.ravel()] if c.dtype == object else [poly(c)] for c in S["all_infection_boundaries"].ravel()]
    return T, [list(x) for x in zip(A, B)], inc


def surface(v, sigma):
    v = gaussian_filter(np.pad(v.astype("f4"), 4), sigma)
    p, f, _, _ = marching_cubes(v, 0.5)
    p = (p - 4) * [1, H, H]
    m = pv.PolyData(p[:, [2, 1, 0]], np.c_[np.full(len(f), 3), f].ravel()).smooth_taubin(n_iter=40, pass_band=0.05)
    return m.compute_normals(auto_orient_normals=True, split_vertices=False)


def shot(meshes, az=0, el=8, size=(960, 660), scale=155, z=122, ring=None):
    """x: patient left, y: back, z: head; the camera looks from the front (az=0)."""
    p = pv.Plotter(off_screen=True, window_size=size, lighting="three lights")
    p.set_background("white")
    for m, color, opacity in meshes:
        if m is not None:
            p.add_mesh(m, color=color, opacity=opacity, smooth_shading=True, ambient=0.15, diffuse=0.8, specular=0.35, specular_power=20)
    if ring is not None:
        p.add_mesh(pv.lines_from_points(np.vstack([ring, ring[:1]])).tube(radius=1.8), color="#C00000")
    a, e = np.radians(az), np.radians(el)
    c = np.array([255.0, 205.0, z])
    d = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
    p.camera_position = [tuple(c + 1200 * d), tuple(c), (0, 0, 1)]
    p.enable_parallel_projection()
    p.camera.parallel_scale = scale
    p.enable_depth_peeling(12)
    p.enable_anti_aliasing("ssaa")
    im = p.screenshot(None, return_img=True)
    p.close()
    return im


def to_ct(imgs, slices, T, shape):
    """Put 128x128 slice images back on the CT grid of the scan (slices without a result stay NaN)."""
    out = np.full(shape, np.nan, "f4")
    y, x = np.mgrid[: shape[1], : shape[2]] * H
    for im, s in zip(imgs, slices):
        t = T[s - 1]
        c, sc = t.mean(0), np.abs(t - t.mean(0)).max()  # the scaling used when the mesh was made
        i, j = (np.floor((g + 1) / 2 * R).astype(int) for g in ((y - c[1]) / sc, (x - c[0]) / sc))
        ok = (i >= 0) & (i < R) & (j >= 0) & (j < R)
        q = np.ones(i.shape, "f4")
        q[ok] = np.nan_to_num(im[i[ok], j[ok]], nan=1.0)
        out[s - 1] = q
    return out


def fill_gaps(b):
    b, have = b.copy(), np.where(~np.isnan(b[:, 0, 0]))[0]
    for z in range(have[0], have[-1]):
        if np.isnan(b[z, 0, 0]):
            lo, hi = have[have < z][-1], have[have > z][0]
            b[z] = b[lo] + (z - lo) / (hi - lo) * (b[hi] - b[lo])
    return np.nan_to_num(b)


def main():
    if not os.path.exists(PRED):
        predict()
    T, L, I = contours()
    shape = (len(T), 216, 256)

    def fill(groups):
        v = np.zeros(shape, bool)
        for z, g in enumerate(groups):
            for p in g:
                if p is not None:
                    v[(z, *polygon(p[:, 1] / H, p[:, 0] / H, shape[1:]))] = True
        return v

    blue, orange = "#3E6FB5", "#D9731A"
    body, lung, inc = surface(fill([[t] for t in T]), 1.6), surface(fill(L), 1.6), surface(fill(I), 1.0)
    ring = np.c_[T[119], np.full(len(T[119]), 119)]
    plt.imsave(f"{OUT}/ct3d_a.png", shot([(body, "#B9BEC4", 0.22), (lung, blue, 0.75), (inc, orange, 1)], -25, 12, (1500, 1150), 235, 135, ring))
    plt.imsave(f"{OUT}/ct3d_b.png", shot([(lung, blue, 1)], size=(1100, 950), scale=165, z=135))
    plt.imsave(f"{OUT}/ct3d_c.png", shot([(lung, blue, 0.12), (inc, orange, 1)], size=(1100, 950), scale=165, z=135))

    P = np.load(PRED)
    fig = plt.figure(figsize=(7.0, 4.75))
    ref = None
    for j, k in enumerate(NAMES):
        v = to_ct(P[k], P["slice"], T, shape)
        nan = np.isnan(v)
        occ = [np.where(nan, np.nan, v < t) for t in (LUNG_T, INC_T)]
        ref = ref or occ
        dice = [2 * np.nansum(o * r) / (np.nansum(o) + np.nansum(r)) for o, r in zip(occ, ref)]
        print(f"{k:8s} volume Dice: lung {dice[0]:.3f}, inclusion {dice[1]:.3f}")
        m, i = surface(fill_gaps(occ[0]), 1.6), surface(fill_gaps(occ[1]), 1.0) if np.nansum(occ[1]) > 200 else None
        rows = [([(m, blue, 1)], {}, 0.685, 0.255), ([(m, blue, 1)], dict(az=-55, el=-22, size=(960, 760), scale=178, z=128), 0.385, 0.29),
                ([(m, blue, 0.13), (i, orange, 1)], {}, 0.125, 0.255)]
        for meshes, view, y0, h in rows:
            a = fig.add_axes([0.035 + j * 0.193, y0, 0.19, h])
            a.imshow(shot(meshes, **view))
            a.axis("off")
        col = "#C00000" if k == "eitgt" else "k"
        for y0, s in ((0.955, NAMES[k]), (0.075, "–" if j == 0 else f"{dice[0]:.2f}"), (0.03, "–" if j == 0 else f"{dice[1]:.2f}")):
            fig.text(0.13 + j * 0.193, y0, s, ha="center", fontsize=8, color=col)
    for y0, s in ((0.115, "Volume Dice"), (0.075, "Lung"), (0.03, "Inclusion")):
        fig.text(0.005, y0, s, fontsize=7)
    for y0, s in ((0.93, "a"), (0.665, "b"), (0.375, "c")):
        fig.text(0.005, y0, s, fontsize=10, fontweight="bold")
    fig.savefig(f"{OUT}/figS1_3d.png", dpi=300)


if __name__ == "__main__":
    main()
