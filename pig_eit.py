"""
Step 7: apply the trained networks (no retraining) to the pig PEEP-trial EIT data (Frerichs et al. 2003).

    python pig_eit.py --gpu 0                 all frames of p1130107.get (acute lung injury)
    python pig_eit.py --gpu 0 --stride 50     quick look, 30 frames
    python pig_eit.py --gpu 0 --scale 0.2 --out results16/pig_injury_scale0p2      amplitude sensitivity (see --scale)
    python pig_eit.py --gpu 0 --get if_data_2003/p1130122.get --out results16/pig_surfactant

What it does
  1. Mesh of a REPRESENTATIVE piglet thorax: outline from EIDORS CT2.mat (CT courtesy of Marc Bodenstein, Mainz).
     This CT is NOT from the animal whose EIT data are used.
  2. 16 point electrodes, equal arc length, no. 1 at the ventral midline, clockwise: the layout of the training data
     and of the Frerichs recordings.
  3. Measured voltages -> units of the training data: dv = (v - v_ref) / v_ref * v_sim(sigma = 1),
     v_ref = mean of the first 10 frames (as in the EIDORS PEEP tutorial).
  4. NOSER (lambda 0.02, as in training) -> network input; same normalisation (norm.json) and Laplacian PE.
  5. Control with a known answer: lungs of 0.8 simulated on the same pig mesh, with and without noise.

Writes to --out: frames.csv (one row per frame and model), summary.csv, control.csv, images.npz (selected frames).
There is no ground truth for the real recording: agreement with NOSER or with the raw signal is not accuracy.
"""
import argparse
import csv
import glob
import json
import math
import os

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import scipy.sparse.linalg as sla
import torch
from matplotlib.path import Path
from scipy.spatial import Delaunay, cKDTree
from torch_geometric.data import Batch, Data
from tqdm import tqdm

from prepare_data import laplacian_pe, raster_index
from train import build

FPS, N_EL = 13.0, 16
PAIRS = [(s, m) for s in range(N_EL) for m in range(N_EL) if (m - s) % N_EL not in (0, 1, 15)]  # EIDORS order


# --------------------------------------------------------------------------- measured data
def read_get(path):
    """Goettingen .get file -> [208, frames], in EIDORS 'no_rotate_meas' order (port of eidors_readdata/untwist)."""
    d = np.fromfile(path, "<f4")
    assert len(d) % 256 == 0, f"{path}: not a whole number of 256-value frames"
    d = d.reshape(-1, 256)[:, :208].reshape(-1, N_EL, 13)  # drive s, then pairs s+2, s+3, ...
    v = np.zeros((len(d), N_EL, N_EL), "f4")
    for s in range(N_EL):
        v[:, s, (s + 2 + np.arange(13)) % N_EL] = d[:, s]
    return np.stack([v[:, s, m] for s, m in PAIRS]).astype(float)


# --------------------------------------------------------------------------- mesh, forward model, NOSER
def resample(poly, h):
    q = np.vstack([poly, poly[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    t = np.linspace(0, s[-1], max(N_EL, round(s[-1] / h)) + 1)[:-1]
    return np.c_[np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])]


def make_mesh(outline, h_edge=0.0045, h_max=0.03, iters=60, seed=0):
    """Graded triangle mesh (distmesh) with the edge length and size range of the training meshes (~14k elements)."""
    rng, bd = np.random.default_rng(seed), resample(outline, h_edge)
    tree, inside = cKDTree(bd), Path(bd)
    size = lambda p: np.minimum(h_max, h_edge + 0.2 * tree.query(p)[0])
    g = np.arange(-1.05, 1.05, h_edge)
    p = np.stack(np.meshgrid(g, g * math.sqrt(3) / 2), -1).astype(float)
    p[1::2, :, 0] += h_edge / 2
    p = p.reshape(-1, 2)
    p = p[inside.contains_points(p)]
    p = p[tree.query(p)[0] > 0.7 * h_edge]
    p = p[rng.random(len(p)) < (h_edge / size(p)) ** 2]
    nb = len(bd)

    def tri(p):
        t = Delaunay(p).simplices
        a, b = p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]
        flat = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) < 1e-9  # collinear boundary nodes
        return t[inside.contains_points(p[t].mean(1)) & ~flat]

    p = np.vstack([bd, p])
    for _ in range(iters):
        t = tri(p)
        e = np.unique(np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)
        d = p[e[:, 0]] - p[e[:, 1]]
        L, h = np.linalg.norm(d, axis=1), size(p[e].mean(1))
        L0 = h * 1.2 * math.sqrt((L ** 2).sum() / (h ** 2).sum())
        f = (np.maximum(L0 - L, 0) / L)[:, None] * d
        F = np.stack([np.bincount(e[:, 0], f[:, k], len(p)) - np.bincount(e[:, 1], f[:, k], len(p)) for k in (0, 1)], 1)
        F[:nb] = 0
        q = p + 0.2 * F
        ok = inside.contains_points(q) & (tree.query(q)[0] > 0.5 * h_edge)
        p[ok] = q[ok]
    t = tri(p)
    used = np.unique(t)
    assert len(used) == len(p) and (used[:nb] == np.arange(nb)).all(), "mesh lost nodes"
    x, y = p[t].transpose(2, 0, 1)
    ar = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    bx, by = bd.T
    poly_area = abs((bx * np.roll(by, -1) - np.roll(bx, -1) * by).sum()) / 2
    assert abs(np.abs(ar).sum() / 2 / poly_area - 1) < 1e-6, "mesh does not fill the outline"
    return p, t.astype(np.int64), nb


def forward(n, e, el, sigma=None):
    """Point-electrode FEM, adjacent drive: voltages [208] and Jacobian [208, elements], EIDORS sign convention."""
    p = n[e]
    a2 = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])
    b = np.stack([p[:, (i + 1) % 3, 1] - p[:, (i + 2) % 3, 1] for i in range(3)], 1) / a2[:, None]
    c = np.stack([p[:, (i + 2) % 3, 0] - p[:, (i + 1) % 3, 0] for i in range(3)], 1) / a2[:, None]
    A = np.abs(a2) / 2
    s = np.ones(len(e)) if sigma is None else sigma
    Ke = (b[:, :, None] * b[:, None] + c[:, :, None] * c[:, None]) * (A * s)[:, None, None]
    K = sp.csc_matrix((Ke.ravel(), (np.repeat(e, 3, 1).ravel(), np.tile(e, (1, 3)).ravel())), shape=(len(n),) * 2)
    B = np.zeros((len(n), N_EL))
    k = np.arange(N_EL)
    B[el, k] -= 1
    B[el[(k + 1) % N_EL], k] += 1
    V = np.zeros_like(B)
    V[1:] = sla.splu(K[1:, 1:]).solve(B[1:])
    M = B.T @ V
    gx, gy = np.einsum("ei,eik->ek", b, V[e]), np.einsum("ei,eik->ek", c, V[e])
    v = -np.array([M[m, s_] for s_, m in PAIRS])
    J = np.stack([(gx[:, m] * gx[:, s_] + gy[:, m] * gy[:, s_]) * A for s_, m in PAIRS])
    return v, J


def noser_matrix(J, lam=0.02):
    """EIDORS inv_solve_diff_GN_one_step with prior_noser (exponent 0.5), written in measurement space."""
    JP = J / np.sqrt((J ** 2).sum(0))
    return JP.T @ np.linalg.inv(JP @ J.T + lam ** 2 * np.eye(len(J)))


def element_graph(e):
    ed = np.sort(np.vstack([e[:, [0, 1]], e[:, [1, 2]], e[:, [2, 0]]]), 1)
    _, inv, cnt = np.unique(ed, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    o = np.argsort(inv, kind="stable")
    o = o[cnt[inv[o]] == 2].reshape(-1, 2) % len(e)
    return np.hstack([o.T, o.T[::-1]])


class Body:
    """Mesh + electrodes + solver + network graph for one thorax outline (y axis: ventral = smallest y)."""

    def __init__(self, outline, kmax=64):
        o = np.asarray(outline, float)
        o = o[np.r_[True, np.abs(np.diff(o, axis=0)).sum(1) > 0]]
        o = o[:-1] if np.allclose(o[0], o[-1]) else o
        x, y = o.T
        if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() < 0:
            o = o[::-1]  # training contours have positive area (clockwise on screen, y down)
        o = resample(o, np.ptp(o) / 2000)
        c = o.mean(0)
        scale = np.abs(o - c).max()
        o = (o - c) / scale
        ventral = o[:, 1] < 0
        o = np.roll(o, -np.where(ventral, np.abs(o[:, 0] - (o[:, 0].min() + o[:, 0].max()) / 2), 9).argmin(), 0)
        self.norm = lambda q: (np.asarray(q, float) - c) / scale
        self.n, self.e, nb = make_mesh(o)
        self.el = np.round(np.arange(N_EL) * nb / N_EL).astype(int) % nb  # boundary nodes are equally spaced
        self.v0, self.J = forward(self.n, self.e, self.el)
        self.R = noser_matrix(self.J)
        self.cen = self.n[self.e].mean(1)
        p = self.n[self.e]
        self.area = np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                           - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])) / 2
        self.area /= self.area.sum()
        ei = element_graph(self.e)
        self.ei, self.pe = torch.from_numpy(ei), torch.from_numpy(laplacian_pe(ei, len(self.e), kmax)).float()
        self.rast = torch.from_numpy(raster_index(self.n, self.e)).long().view(1, -1)

    def graph(self, u, nm, k):
        x = torch.from_numpy(self.R @ u).float().view(-1, 1)
        d = Data(x=(x - nm["x_mean"]) / nm["x_std"], edge_index=self.ei, rast=self.rast,
                 u=((torch.from_numpy(u).float() - torch.tensor(nm["u_mean"])) / torch.tensor(nm["u_std"])).view(1, -1),
                 pe=self.pe[:, :k] * math.sqrt(len(self.e)))
        return Batch.from_data_list([d])


# --------------------------------------------------------------------------- networks
def load_models(root, names, dev):
    out = {}
    for name in names:
        for p in sorted(glob.glob(os.path.join(root, name))):
            if not os.path.exists(os.path.join(p, "best.pt")):
                continue
            a = argparse.Namespace(**json.load(open(os.path.join(p, "config.json"))))
            net = build(a, a.n_meas)
            net.load_state_dict(torch.load(os.path.join(p, "best.pt"), map_location="cpu", weights_only=True))
            out[os.path.basename(p)] = (net.to(dev).eval(), a.k)
    assert out, f"no trained runs found in {root}"
    return out


@torch.no_grad()
def predict(net, k, body, u, nm, dev):
    with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
        return net(body.graph(u, nm, k).to(dev)).float().cpu().numpy().astype(float)


def frame_stats(body, s):
    """Conductivity-drop image (1 - sigma) -> global value, quadrant shares, dorsal share, involved area."""
    d = np.clip(1 - s, 0, None) * body.area
    tot = d.sum() + 1e-12
    left, dors = body.cen[:, 0] > 0, body.cen[:, 1] > 0  # screen right = patient's left
    q = [100 * d[a & b].sum() / tot for a, b in ((~left, ~dors), (left, ~dors), (~left, dors), (left, dors))]
    return dict(global_drop=float(((1 - s) * body.area).sum()), RV=q[0], LV=q[1], RD=q[2], LD=q[3],
                dorsal_pct=q[2] + q[3], area_below_0p9=100 * body.area[s < 0.9].sum(), sigma_min=s.min(), sigma_max=s.max())


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else float("nan")


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--get", default=os.path.join(here, "if_data_2003", "p1130107.get"))
    ap.add_argument("--ct", default=os.path.join(here, "CT2.mat"))
    ap.add_argument("--runs", default=os.path.join(here, "runs16"))
    ap.add_argument("--cache", default=os.path.join(here, "cache16"))
    ap.add_argument("--out", default=os.path.join(here, "results16", "pig_injury"))
    ap.add_argument("--models", nargs="+", default=["eitgt_L4_H8_d128_k16_mse_a0.90", "eitgt_L4_H8_d128_k16_mse_a0.90_s[12]",
                                                    "eitgt_L13_H8_d128_k16_mse_a0.90", "eitgt_L13_H8_d128_k16_mse_a0.90_s[12]",
                                                    "graph_resnet_d304", "graph_resnet_d304_s[12]"])
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply dv; 0.2 brings the peak-PEEP NOSER contrast into the training range (-0.4)")
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
    nm = json.load(open(os.path.join(a.cache, "norm.json")))
    nets = load_models(a.runs, a.models, dev)

    ct = sio.loadmat(a.ct)
    screen = lambda q: np.c_[372 - q[:, 0], q[:, 1]]  # as plotted by EIDORS pig_body01.m: ventral up, y down
    body = Body(screen(ct["trunk"]))
    lung = Path(body.norm(screen(ct["lung"]))).contains_points(body.cen)
    print(f"mesh: {len(body.n)} nodes, {len(body.e)} elements | device {dev} | models {list(nets)}")

    # ---- control: known lungs on the pig mesh ------------------------------
    true = np.where(lung, 0.8, 1.0)
    du = forward(body.n, body.e, body.el, true)[0] - body.v0
    rng, rows = np.random.default_rng(0), []
    for noise in (0.0, 0.001, 0.005):
        u = du + noise * np.abs(body.v0) * rng.standard_normal(208)
        img = {"NOSER": 1 + body.R @ u} | {k: predict(m, kk, body, u, nm, dev) for k, (m, kk) in nets.items()}
        for k, s in img.items():
            hit = s < 0.9
            rows.append(dict(model=k, noise_pct=100 * noise, rmse=math.sqrt((body.area * (s - true) ** 2).sum()),
                             lung_dice=2 * body.area[hit & lung].sum() / (body.area[hit].sum() + body.area[lung].sum()),
                             lung_mean=np.average(s[lung], weights=body.area[lung]),
                             outside_mean=np.average(s[~lung], weights=body.area[~lung])))
    write(os.path.join(a.out, "control.csv"), rows)
    for r in rows:
        print("control", {k: round(float(v), 3) if isinstance(v, float) else v for k, v in r.items()})

    # ---- real recording ----------------------------------------------------
    v = read_get(a.get)
    ref = v[:, :10].mean(1)
    assert (np.abs(ref) > 0).all(), "a reference voltage is zero"
    rel = (v - ref[:, None]) / ref[:, None]
    frames = np.arange(0, v.shape[1], a.stride)
    raw = np.median(rel, 0)
    U = a.scale * rel * body.v0[:, None]
    z = np.abs((U[:, frames] - np.array(nm["u_mean"])[:, None]) / np.array(nm["u_std"])[:, None])
    print(f"{os.path.basename(a.get)}: {v.shape[1]} frames, |dv/v| median {np.median(np.abs(rel)):.4f}, max {np.abs(rel).max():.3f}; "
          f"network voltage input: median |z| {np.median(z):.2f}, share beyond 3 SD of training {100 * (z > 3).mean():.1f}%")
    keep = np.unique(np.linspace(0, len(frames) - 1, 16).round().astype(int))
    rows, stack = [], {}
    names = ["NOSER"] + list(nets)
    sums = {k: np.zeros((3, len(frames))) for k in names}
    for i, t in enumerate(tqdm(frames, desc="frames")):
        u = U[:, t]
        img = {"NOSER": 1 + body.R @ u} | {k: predict(m, kk, body, u, nm, dev) for k, (m, kk) in nets.items()}
        for k, s in img.items():
            st = frame_stats(body, s)
            sums[k][:, i] = st["global_drop"], st["dorsal_pct"], corr(s, img["NOSER"])
            rows.append(dict(frame=int(t), time_s=t / FPS, model=k, raw_median_rel_dv=raw[t], corr_with_noser_image=sums[k][2, i]) | st)
            if i in keep:
                stack.setdefault(k, []).append(s.astype("f4"))
    write(os.path.join(a.out, "frames.csv"), rows)
    np.savez_compressed(os.path.join(a.out, "images.npz"), nodes=body.n, elems=body.e, electrodes=body.el, lung_ct=lung,
                        frames=frames[keep], **{k: np.stack(s) for k, s in stack.items()})
    hi = np.abs(raw[frames]) > 0.5 * np.abs(raw[frames]).max()  # frames with a clear change
    summ = []
    for k in names:
        g = sums[k][0]
        summ.append(dict(model=k, r_global_vs_raw=corr(g, raw[frames]), r_global_vs_noser=corr(g, sums["NOSER"][0]),
                         image_corr_with_noser_hi=float(np.nanmean(sums[k][2][hi])), dorsal_pct_hi=float(sums[k][1][hi].mean()),
                         global_drop_first10=float(g[:max(1, 10 // a.stride)].mean()), global_drop_max=float(g.max()), n_frames=len(frames)))
    write(os.path.join(a.out, "summary.csv"), summ)
    for r in summ:
        print("pig", {k: round(float(v), 3) if isinstance(v, float) else v for k, v in r.items()})
    print("written:", a.out)


if __name__ == "__main__":
    main()
