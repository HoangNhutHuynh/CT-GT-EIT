"""
Control simulation on the piglet mesh: lungs of 0.8, Gaussian noise of 0.5 % of each homogeneous voltage, 20 realizations; realization 0 has no noise.

    python pig_control.py            needs CT2.mat (EIDORS website) and the weights in runs16

Writes results16/pig_control.csv: RMSE weighted by element area, unweighted RMSE and lung overlap (Dice, region below 0.90) of every image.
"""
import csv
import json

import numpy as np
import scipy.io as sio
import torch
from matplotlib.path import Path

from pig_eit import Body, forward, load_models, predict

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
nm = json.load(open("cache16/norm.json"))
nets = load_models("runs16", [m + s for m in ("eitgt_L4_H8_d128_k16_mse_a0.90", "graph_resnet_d304_PE", "graph_resnet_d304") for s in ("", "_s[12]")], dev)
ct = sio.loadmat("CT2.mat")
screen = lambda q: np.c_[372 - q[:, 0], q[:, 1]]                              # ventral side up, as in pig_eit.py
b = Body(screen(ct["trunk"]))
lung = Path(b.norm(screen(ct["lung"]))).contains_points(b.cen)
true = np.where(lung, 0.8, 1.0)
du = forward(b.n, b.e, b.el, true)[0] - b.v0
rng, rows = np.random.default_rng(0), []
for i in range(21):
    u = du + (0 if i == 0 else 0.005) * np.abs(b.v0) * rng.standard_normal(208)
    img = {"one-step": 1 + b.R @ u} | {k: predict(m, kk, b, u, nm, dev) for k, (m, kk) in nets.items()}
    for k, s in img.items():
        h = s < 0.9
        rows.append(dict(realization=i, noise_percent=0 if i == 0 else 0.5, method=k, rmse_area=float(np.sqrt(np.average((s - true) ** 2, weights=b.area))),
                         rmse=float(np.sqrt(((s - true) ** 2).mean())), dice=2 * b.area[h & lung].sum() / (b.area[h].sum() + b.area[lung].sum())))
    print(i, flush=True)
with open("results16/pig_control.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
