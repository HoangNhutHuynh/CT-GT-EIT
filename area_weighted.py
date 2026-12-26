"""
RMSE weighted by area on the original meshes: the error over the pixels of the 128 x 128 grid instead of the error over the elements.

    python area_weighted.py --data EIT_GT_data                  all test slices of the main split, three runs of each network
    python area_weighted.py --data EIT_GT_data --ten_scans      the slices of robustness_ten_scans.py, one run per scan

EIT_GT_data holds the packed files scan_01.npz ... scan_10.npz (pack_data.py). The unweighted RMSE of every image is compared with the value
stored after training, so the script also checks that the packed data belong to the archived weights.
"""
import argparse
import csv
import json
import os

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from cv import PAIRS
from eitgt import per_sample_metrics
from pig_eit import load_models

MAIN = ["eitgt_L4_H8_d128_k16_mse_a0.90", "graph_resnet_d304_PE"]


def slices(path, names):
    """Graph of each named slice of one packed scan; x and u are not yet standardized."""
    z = {k: v for k, v in np.load(path).items()}
    e, p = np.r_[0, np.cumsum(z["n_elem"])], np.r_[0, np.cumsum(z["n_pair"])]
    for i, n in enumerate(map(str, z["name"])):
        if n not in names:
            continue
        a, h = slice(e[i], e[i + 1]), z["pairs"][:, p[i]:p[i + 1]].astype("i8")
        t = lambda v, d="f4": torch.from_numpy(v.astype(d))
        yield n, Data(x=t(z["one_step"][a]).view(-1, 1), y=t(z["conductivity"][a]), u=t(z["voltage"][i]).view(1, -1),
                      edge_index=torch.from_numpy(np.hstack([h, h[::-1]])), pe=t(z["encoding"][a]) * (e[i + 1] - e[i]) ** 0.5,
                      rast=t(z["pixel_to_element"][i], "i8").view(1, -1))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ten_scans", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    read = lambda p: {r["name"]: float(r["rmse"]) for r in csv.DictReader(open(p))}
    main_test = json.load(open("cache16/splits.json"))["test"]
    if a.ten_scans:                                                          # (norm file, networks, slices) per group of scans
        jobs = [("cache16/norm.json", "runs16", MAIN, main_test[::5])]
        for f, pair in PAIRS.items():
            t = json.load(open(f"cache_cv/f{f}/splits.json"))["test"]
            sel = [n for s in pair for n in sorted(n for n in t if int(n[1:4]) == s)[::10]]
            jobs.append((f"cache_cv/f{f}/norm.json", "runs_cv", [f"f{f}_eitgt_L4", f"f{f}_graph_resnet_d304_PE"], sel))
    else:
        jobs = [("cache16/norm.json", "runs16", [m + s for m in MAIN for s in ("", "_s[12]")], main_test)]
    rows = []
    for norm, folder, runs, names in jobs:
        q = json.load(open(norm))
        nets = load_models(folder, runs, dev)
        stored = {r: read(next(p for p in (f"{folder}/{r}/eval_extra.csv", f"{folder}/{r}/per_sample.csv") if os.path.exists(p))) for r in nets}
        for s in sorted({int(n[1:4]) for n in names}):
            for n, d in slices(os.path.join(a.data, f"scan_{s:02d}.npz"), set(names)):
                one = 1 + d.x.view(-1).numpy()
                img = {"one-step": one, "thresholded": np.where(one < 0.9, 0.8, 1.0)}
                g = d.clone()
                g.x, g.u = (d.x - q["x_mean"]) / q["x_std"], (d.u - torch.tensor(q["u_mean"])) / torch.tensor(q["u_std"])
                for r, (net, _) in nets.items():
                    img[r] = net(Batch.from_data_list([g]).to(dev)).float().cpu().numpy()
                y, k = d.y.numpy(), d.rast[d.rast >= 0].numpy()
                for m, v in img.items():
                    w = dict(name=n, scan=s, method=m, rmse=float(np.sqrt(((v - y) ** 2).mean())), rmse_area=float(np.sqrt(((v[k] - y[k]) ** 2).mean())),
                             ssim=float(per_sample_metrics(torch.from_numpy(np.float32(v)), Batch.from_data_list([d]), 0.5, 1.0)["ssim"]))
                    assert m not in stored or abs(w["rmse"] - stored[m][n]) < 3e-3, (n, m, w["rmse"], stored[m][n])
                    rows.append(w)
                print(n, flush=True)
    out = a.out or f"results16/area_weighted{'_ten_scans' if a.ten_scans else ''}.csv"
    with open(out, "w", newline="") as h:
        w = csv.DictWriter(h, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
