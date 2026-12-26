"""
Changed-condition test of the paper on all ten scans (Fig. 5). Nothing is trained and no setting is chosen again.

    python robustness_ten_scans.py                    231 slices, one to six minutes per slice on one CPU core
    python robustness_ten_scans.py --part 0/4         first of four parallel parts (give each its own --out)

Every tenth slice of scans 1, 2, 3, 5, 6, 7, 9 and 10 is reconstructed by the networks of the cross-validation fold that tested its scan
(runs_cv/f<fold>_*, standardized with cache_cv/f<fold>/norm.json), and every fifth slice of scans 4 and 8 by the networks of the main split
(runs16, cache16/norm.json). Conditions, methods, solver settings and random draws are those of robustness.py, with one more condition:
elec0 has the displaced electrodes of "elec" in the data only, and the reference voltages use the nominal positions.
Columns: rmse over the elements, rmse_area weighted by element area, near = share of the lung area within 0.03 of the true lung value.
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import scipy.io as sio
import torch

import robustness as rb
from cv import PAIRS


def nominal_reference(sl, fine, seed):
    """Condition "elec0": the electrodes are displaced as in "elec", but the reference voltages use the nominal positions."""
    rng = np.random.default_rng(seed)
    rng.standard_normal(208)                                                 # the noise that simulate() draws first
    el = (fine.el + np.round(rng.standard_normal(rb.N_EL) * 0.05 * fine.nb / rb.N_EL).astype(int)) % fine.nb
    return rb.forward(fine.n, fine.e, el, sl.label(fine.cen))[0] - rb.forward(fine.n, fine.e, fine.el)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--covid", default="Covid")
    ap.add_argument("--folds", default="cache_cv")
    ap.add_argument("--runs", default="runs_cv")
    ap.add_argument("--main_cache", default="cache16")
    ap.add_argument("--main_runs", default="runs16")
    ap.add_argument("--out", default="results16/robustness_ten_scans.csv")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--keep", default="", help="folder for the simulated voltages")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold = {s: f for f, p in PAIRS.items() for s in p}                       # 0: main split (scans 4 and 8)
    nm = {f: json.load(open(os.path.join(a.folds, f"f{f}", "norm.json"))) for f in PAIRS}
    nets = {f: rb.load_models(a.runs, [f"f{f}_eitgt_L4", f"f{f}_graph_resnet_d304_PE"], dev) for f in PAIRS}
    nm[0] = json.load(open(os.path.join(a.main_cache, "norm.json")))
    nets[0] = rb.load_models(a.main_runs, ["eitgt_L4_H8_d128_k16_mse_a0.90", "graph_resnet_d304_PE"], dev)
    label = lambda k: "EIT-GT" if "eitgt" in k else "Graph-ResNet-PE"
    todo = json.load(open(os.path.join(a.main_cache, "splits.json")))["test"][::5]
    for f in PAIRS:
        names = json.load(open(os.path.join(a.folds, f"f{f}", "splits.json")))["test"]
        for s in PAIRS[f]:
            todo += sorted(n for n in names if int(n[1:4]) == s)[::10]
    todo = [todo[i] for i in np.random.default_rng(0).permutation(len(todo))]
    i0, n0 = map(int, a.part.split("/"))
    todo = todo[i0::n0]
    done = {r["name"] for r in csv.DictReader(open(a.out))} if os.path.exists(a.out) else set()
    mats = {}
    for i, name in enumerate(todo[: a.limit or None]):
        if name in done:
            continue
        t0 = time.time()
        scan, z = int(name[1:4]), int(name[5:])
        f = fold.get(scan, 0)
        if scan not in mats:
            mats[scan] = sio.loadmat(os.path.join(a.covid, f"scan_{scan - 1:03d}_all_slices.mat"))
        sl, m, v0, J = rb.build_slice(mats[scan], scan, z)
        fine = rb.Mesh(sl.o, 0.003, 0.018, 1, iters=25)
        if (sl.label(fine.cen) == rb.BG).all() or (sl.label(m.cen) == rb.BG).all():
            print(f"{name}: lung region smaller than the mesh elements, left out", flush=True)
            continue
        U = {"same": rb.forward(m.n, m.e, m.el, sl.label(m.cen))[0] - v0}
        U |= rb.simulate(sl, fine, rb.CONDS, np.random.default_rng(1000 * scan + z), {})
        U["elec0"] = nominal_reference(sl, fine, 1000 * scan + z)
        if a.keep:
            np.save(os.path.join(a.keep, f"u_{name}.npy"), np.stack([U[k] for k in ("same", "fine", "elec", "elec0")]))
        R, tv = rb.gn_matrix(J, 0.02), rb.TV(m, v0, J)
        g = rb.element_graph(m.e)
        ei, pe = torch.from_numpy(g), torch.from_numpy(rb.laplacian_pe(g, len(m.e), 16)).float()
        rast = torch.from_numpy(rb.raster_index(m.n, m.e)).long().view(1, -1)
        rows = []
        for c, u in U.items():
            lung = float(c[4:]) if c.startswith("lung") else rb.LUNG
            y = sl.label(m.cen, lung=lung, inc=float(c[4:]) if c.startswith("incl") else rb.INC)
            img = {"onestep": 1 + R @ u}
            img["onestep_thresholded"] = np.where(img["onestep"] < 0.9, rb.LUNG, rb.BG)
            img["tv"] = tv.solve(u, rb.TV_VAL.get(c.rstrip("0") if c == "elec0" else c, 1e-7))
            if c == "elec0":
                img["onestep_tuned"] = 1 + rb.gn_matrix(J, 0.1) @ u
            img |= {label(k): rb.run_net(n, kk, R @ u, u, pe, ei, rast, nm[f], dev) for k, (n, kk) in nets[f].items()}
            for k, s in img.items():
                q = rb.score(s, y, m, rast, lung)
                w = m.area * (y == lung)
                q["near"] = float(w[np.abs(s - lung) < 0.03].sum() / w.sum()) if w.any() else float("nan")
                rows.append(dict(name=name, scan=scan, fold=f, cond=c, method=k, n_elem=len(y)) | q)
        new = not os.path.exists(a.out)
        with open(a.out, "a", newline="") as h:
            w = csv.DictWriter(h, list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
        print(f"{i + 1}/{len(todo)} {name} {len(y)} elements, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
