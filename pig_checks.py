"""
Two checks behind the porcine section (no training, CPU is enough).

    python pig_checks.py --pig if_data_2003/p1130107.get --ct2 CT2.mat --cache cache16 --runs runs16

1. amplitude.csv     dorsal share of the change when the peak frame (x0.2) or simulated lungs are scaled down, pattern unchanged
2. equivariant.csv   21 frames, each normalised to the amplitude of simulated lungs, passed through the network and scaled back
CT2.mat is the piglet image distributed with EIDORS; frame 784 is the frame of peak PEEP.
"""
import argparse
import csv
import json
import os

import numpy as np
import scipy.io as sio
import torch
from matplotlib.path import Path

import pig_eit as pe

PEAK = 784


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pig", default="if_data_2003/p1130107.get")
    ap.add_argument("--ct2", default="CT2.mat")
    ap.add_argument("--cache", default="cache16")
    ap.add_argument("--runs", default="runs16")
    ap.add_argument("--models", nargs="+", default=["eitgt_L4*"])
    ap.add_argument("--out", default="results16")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nm = json.load(open(os.path.join(a.cache, "norm.json")))
    nets = pe.load_models(a.runs, a.models, dev)
    ct = sio.loadmat(a.ct2)
    scr = lambda q: np.c_[372 - q[:, 0], q[:, 1]]                            # image coordinates, dorsal side down
    B = pe.Body(scr(ct["trunk"]))
    lung = Path(B.norm(scr(ct["lung"]))).contains_points(B.cen)
    v = pe.read_get(a.pig)
    ref = v[:, :10].mean(1)
    rel = (v - ref[:, None]) / ref[:, None]
    du = pe.forward(B.n, B.e, B.el, np.where(lung, .8, 1.))[0] - B.v0

    rows = []
    for tag, u0 in (("simulated lungs", du), ("peak frame x0.2", .2 * rel[:, PEAK] * B.v0)):
        for s in (1, .6, .4, .25, .15, .08):
            r = dict(input=tag, scale=s, onestep=pe.frame_stats(B, 1 + B.R @ (s * u0))["dorsal_pct"])
            for k, (m, kk) in nets.items():
                r[k] = pe.frame_stats(B, pe.predict(m, kk, B, s * u0, nm, dev))["dorsal_pct"]
            rows.append(r)
    write(os.path.join(a.out, "pig_amplitude.csv"), rows)

    lev, rows = np.linalg.norm(du / B.v0), []
    for t in np.r_[0, 260:1500:62]:
        u, s = rel[:, t] * B.v0, max(np.linalg.norm(rel[:, t]) / lev, 1e-9)
        q = pe.frame_stats(B, 1 + B.R @ u)
        r = dict(frame=int(t), measured=np.median(rel[:, t]), onestep_drop=q["global_drop"], onestep_dorsal=q["dorsal_pct"])
        for k, (m, kk) in nets.items():
            q = pe.frame_stats(B, 1 + s * (pe.predict(m, kk, B, u / s, nm, dev) - 1))
            r[k + "_drop"], r[k + "_dorsal"] = q["global_drop"], q["dorsal_pct"]
        rows.append(r)
    write(os.path.join(a.out, "pig_equivariant.csv"), rows)
    for k in nets:
        print(k, "correlation with the measured signal over 21 frames: %.4f" % np.corrcoef([r[k + "_drop"] for r in rows], [r["measured"] for r in rows])[0, 1])


if __name__ == "__main__":
    main()
