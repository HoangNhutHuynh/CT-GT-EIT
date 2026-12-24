"""
Step 8 (no training): test slices simulated again, away from the ideal conditions of the training data.

    python robustness.py --every 5 --gpu 0        every fifth test slice, all conditions (CPU works, slowly)

For each slice the thorax outline is meshed twice, independently: a reconstruction mesh with the element sizes of the
training meshes, and a finer simulation mesh. Conditions:
    same       simulated and reconstructed on the same mesh, no noise (as in training)
    fine       simulated on the finer mesh, no noise
    n0.1, n0.5, n1.0   fine + Gaussian noise, SD = 0.1, 0.5 or 1 % of each simulated homogeneous voltage
    elec       fine + electrodes displaced along the outline (SD 5 % of the electrode spacing), positions unknown to the solver
    lung0.9, lung0.7, incl1.0   fine, with another conductivity of the lung or of the inclusion
Methods: one-step image as in the paper (lambda 0.02), one-step image with lambda chosen on validation scans, the
one-step image thresholded at 0.90 (0.8 below, 1.0 above), iterated total variation (weights chosen on validation scans),
and the trained networks. Nothing is retrained.
"""
import argparse
import csv
import json
import math
import os
import time

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import scipy.sparse.linalg as sla
import torch
from matplotlib.path import Path
from torch_geometric.data import Batch, Data

from eitgt import per_sample_metrics, rasterize
from pig_eit import N_EL, element_graph, forward, load_models, make_mesh
from prepare_data import laplacian_pe, raster_index

BG, LUNG, INC = 1.0, 0.8, 0.5
# lowest mean RMSE on 18 slices of the validation scans 3 and 9; "elec" was not tuned and takes the values of 0.5 % noise
LAM_VAL = {"n0.5": 0.1, "n1.0": 0.1, "elec": 0.1}                          # all other conditions 0.02, the value of the paper
TV_VAL = {"n0.5": 3e-6, "n1.0": 1e-5, "elec": 3e-6}                        # all other conditions 1e-7
NOISE = {"n0.1": 0.001, "n0.5": 0.005, "n1.0": 0.01}


# ---------------------------------------------------------------- geometry of one CT slice
def contour(c):
    return np.asarray(c, float).reshape(-1, 2) if c.size >= 6 else None


class Slice:
    """Outline, lungs and infected regions in the coordinates of the training data."""

    def __init__(self, S, z):
        g = lambda k: S[f"all_{k}_boundaries"].ravel()[z - 1]
        o = contour(g("thorax"))[::-1]
        c = o.mean(0)
        s = np.abs(o - c).max()
        f = lambda p: None if p is None else (p - c) / s
        self.o, self.lungs = f(o), [f(contour(g(k))) for k in ("rlung", "llung")]
        i = g("infection")
        self.inc = [f(contour(p)) for p in i.ravel()] if i.dtype == object else []  # single contours are skipped, as in the data set

    def label(self, cen, lung=LUNG, inc=INC):
        y = np.full(len(cen), BG)
        for ps, v in ((self.lungs, lung), (self.inc, inc)):
            for p in ps:
                if p is not None:
                    y[Path(p).contains_points(cen)] = v
        return y


class Mesh:
    def __init__(self, o, h_edge, h_max, seed, iters=60):
        o = o[np.r_[True, np.abs(np.diff(o, axis=0)).sum(1) > 0]]
        P = np.linalg.norm(np.diff(np.vstack([o, o[:1]]), axis=0), axis=1).sum()
        m = max(1, round(P / h_edge / N_EL))
        self.n, self.e, self.nb = make_mesh(o, P / (N_EL * m), h_max, iters=iters, seed=seed)
        self.el = np.arange(N_EL) * m
        assert self.nb == N_EL * m
        p = self.n[self.e]
        self.cen = p.mean(1)
        self.area = np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])) / 2


# ---------------------------------------------------------------- classical solvers
def gn_matrix(J, lam, p=0.5):
    JP = J / (J ** 2).sum(0) ** p
    return JP.T @ np.linalg.inv(JP @ J.T + lam ** 2 * np.eye(len(J)))


class TV:
    """Total variation with positivity, relinearised: min 1/2|V(s)-v|^2 + a TV(s), ADMM inner loop on the element graph."""

    def __init__(self, m, v0, J0):
        self.m, self.v0, self.J0 = m, v0, J0
        ei = element_graph(m.e)
        ei = ei[:, : ei.shape[1] // 2]
        ed = [np.sort(m.e[i][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 3, 2), 2) for i in ei]
        same = (ed[0][:, :, None] == ed[1][:, None]).all(-1)
        k = same.any(2).argmax(1)
        q = m.n[ed[0][np.arange(len(k)), k]]
        L = np.linalg.norm(q[:, 0] - q[:, 1], axis=1)                        # TV of a piecewise constant image: jump x edge length
        r = np.arange(ei.shape[1])
        self.D = sp.csr_matrix((np.r_[L, -L], (np.r_[r, r], ei.ravel())), shape=(len(r), len(m.e)))

        self.H = sla.splu((self.D.T @ self.D + 1e-6 * sp.eye(len(m.e))).tocsc())

    def solve(self, u, a, outer=3, inner=200):
        """u: measured difference voltages; a: weight of the total variation."""
        s, J, v = np.ones(len(self.m.e)), self.J0, self.v0
        z, w = np.zeros(self.D.shape[0]), np.zeros(self.D.shape[0])
        rho = a / 2.5e-4                                                     # soft threshold: 5 % of a 0.2 jump over an edge of 0.025
        for k in range(outer):
            if k:
                v, J = forward(self.m.n, self.m.e, self.m.el, s)
            b = self.v0 + u - v + J @ (s - 1)                                # linearised data equation for d = s - 1
            HJ = self.H.solve(J.T) / rho
            C = np.linalg.inv(np.eye(len(J)) + J @ HJ)
            Jb = J.T @ b
            for _ in range(inner):
                q = self.H.solve(Jb / rho + self.D.T @ (z - w))
                d = q - HJ @ (C @ (J @ q))
                e = self.D @ d
                z = np.sign(e + w) * np.maximum(np.abs(e + w) - a / rho, 0)
                w += e - z
            s = np.clip(1 + d, 0.05, 3)
        return s


# ---------------------------------------------------------------- one slice, all conditions
def simulate(sl, fine, conds, rng, stats):
    """difference voltages for each condition; V0 of the same body and electrodes as reference."""
    v0 = forward(fine.n, fine.e, fine.el)[0]
    y = sl.label(fine.cen)
    base = forward(fine.n, fine.e, fine.el, y)[0] - v0
    out = {}
    e = rng.standard_normal(208)
    for c in conds:
        if c == "fine":
            out[c] = base
        elif c in NOISE:
            out[c] = base + NOISE[c] * np.abs(v0) * e
        elif c == "elec":
            step = fine.nb / N_EL
            el = (fine.el + np.round(rng.standard_normal(N_EL) * 0.05 * step).astype(int)) % fine.nb
            out[c] = forward(fine.n, fine.e, el, y)[0] - forward(fine.n, fine.e, el)[0]
        elif c.startswith("lung"):
            out[c] = forward(fine.n, fine.e, fine.el, sl.label(fine.cen, lung=float(c[4:])))[0] - v0
        elif c.startswith("incl"):
            out[c] = forward(fine.n, fine.e, fine.el, sl.label(fine.cen, inc=float(c[4:])))[0] - v0
    stats["snr_db"] = {c: 20 * math.log10(np.linalg.norm(base) / np.linalg.norm(NOISE[c] * np.abs(v0) * e)) for c in NOISE if c in conds}
    return out


def score(s, y, m, rast, lung_value=LUNG, dr=0.5):
    d = Data(x=torch.zeros(len(y), 1), y=torch.from_numpy(y).float(), rast=rast)
    d = Batch.from_data_list([d])
    p = torch.from_numpy(np.asarray(s)).float()
    q = {k: float(v) for k, v in per_sample_metrics(p, d, dr, 1.0).items() if k in ("rmse", "ssim")}
    (ip, k), (it, _) = rasterize(p, d), rasterize(d.y, d)
    k = k > 0
    dice = lambda a, b: float(2 * (a & b).sum() / (a.sum() + b.sum())) if b.any() else float("nan")
    lung, inc = np.isin(y, (0.6, 0.7, 0.8, 0.9)), None
    q["rmse_area"] = math.sqrt(np.average((s - y) ** 2, weights=m.area))
    mid = (BG + lung_value) / 2                                              # halfway between lung and background; 0.90 in the paper
    q["lung_dice"] = dice((ip < mid) & k, (it < mid) & k)
    q["inc_dice"] = dice((ip < 0.65) & k, (it < 0.65) & k)
    q["inc_fp"] = float((ip[k & (it >= 0.65)] < 0.65).float().mean())
    q["lung_mean"] = float(np.average(s[lung], weights=m.area[lung])) if lung.any() else float("nan")
    q["bg_mean"] = float(np.average(s[y == 1], weights=m.area[y == 1]))
    return q


@torch.no_grad()
def run_net(net, k, x, u, pe, ei, rast, nm, dev):
    d = Data(x=(torch.from_numpy(x).float().view(-1, 1) - nm["x_mean"]) / nm["x_std"], edge_index=ei, rast=rast,
             u=((torch.from_numpy(u).float() - torch.tensor(nm["u_mean"])) / torch.tensor(nm["u_std"])).view(1, -1),
             pe=pe[:, :k] * math.sqrt(len(x)))
    return net(Batch.from_data_list([d]).to(dev)).float().cpu().numpy()


CONDS = ["fine", "n0.1", "n0.5", "n1.0", "elec", "lung0.9", "lung0.7", "incl1.0"]
MODELS = ["eitgt_L4_H8_d128_k16_mse_a0.90", "eitgt_L4_H8_d128_k16_mse_a0.90_s[12]", "graph_resnet_d304_PE", "graph_resnet_d304_PE_s[12]"]


def build_slice(S, scan, z, seed=0):
    sl = Slice(S, z)
    m = Mesh(sl.o, 0.0045, 0.03, seed)
    v0, J = forward(m.n, m.e, m.el)
    return sl, m, v0, J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--covid", default="Covid")
    ap.add_argument("--cache", default="cache16")
    ap.add_argument("--runs", default="runs16")
    ap.add_argument("--out", default="results16/robustness.csv")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--models", nargs="+", default=MODELS)
    a = ap.parse_args()
    dev = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
    nm = json.load(open(os.path.join(a.cache, "norm.json")))
    nets = load_models(a.runs, a.models, dev)
    names = json.load(open(os.path.join(a.cache, "splits.json")))["test"][a.offset::a.every]
    names = [names[i] for i in np.random.default_rng(0).permutation(len(names))]       # an interrupted run covers both scans evenly
    done = {r["name"] for r in csv.DictReader(open(a.out))} if os.path.exists(a.out) else set()
    mats = {}
    for i, name in enumerate(names):
        if name in done:
            continue
        t0 = time.time()
        scan, z = int(name[1:4]), int(name[5:])
        if scan not in mats:
            mats[scan] = sio.loadmat(os.path.join(a.covid, f"scan_{scan - 1:03d}_all_slices.mat"))
        rng = np.random.default_rng(1000 * scan + z)
        sl, m, v0, J = build_slice(mats[scan], scan, z)
        fine = Mesh(sl.o, 0.003, 0.018, 1, iters=25)
        st = {}
        U = {"same": forward(m.n, m.e, m.el, sl.label(m.cen))[0] - v0}
        U |= simulate(sl, fine, CONDS, rng, st)
        R, Rt, tv = gn_matrix(J, 0.02), gn_matrix(J, 0.1), TV(m, v0, J)
        ei_ = element_graph(m.e)
        ei, pe = torch.from_numpy(ei_), torch.from_numpy(laplacian_pe(ei_, len(m.e), 16)).float()
        rast = torch.from_numpy(raster_index(m.n, m.e)).long().view(1, -1)
        rows = []
        for c, u in U.items():
            y = sl.label(m.cen, lung=float(c[4:]) if c.startswith("lung") else LUNG, inc=float(c[4:]) if c.startswith("incl") else INC)
            img = {"onestep": 1 + R @ u, "onestep_tuned": 1 + (Rt if LAM_VAL.get(c) == 0.1 else R) @ u}
            img["onestep_thresholded"] = np.where(img["onestep"] < 0.9, LUNG, BG)     # 0.90: chosen on validation scans
            img["tv"] = tv.solve(u, TV_VAL.get(c, 1e-7))
            img |= {k: run_net(n, kk, R @ u, u, pe, ei, rast, nm, dev) for k, (n, kk) in nets.items()}
            if c == "fine" and i % 3 == 0:                                                # arbitrary signs of the encoding vectors
                for j in range(3):
                    sg = torch.from_numpy(np.random.default_rng(j).choice([-1.0, 1.0], 16)).float()
                    img |= {f"{k}|signs{j}": run_net(n, kk, R @ u, u, pe * sg, ei, rast, nm, dev) for k, (n, kk) in nets.items()}
            for k, s in img.items():
                q = score(s, y, m, rast, float(c[4:]) if c.startswith("lung") else LUNG)
                inc = sl.label(m.cen) == INC
                q["inc_mean"] = float(np.average(s[inc], weights=m.area[inc])) if inc.any() else float("nan")
                rows.append(dict(name=name, scan=scan, cond=c, method=k, snr_db=st["snr_db"].get(c, ""), n_elem=len(y)) | q)
        new = not os.path.exists(a.out)
        with open(a.out, "a", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
        print(f"{i + 1}/{len(names)} {name} {len(y)} elements, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
