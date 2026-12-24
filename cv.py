"""
Cross-validation over CT scans: every scan is a test scan once. Trains EIT-GT (4 blocks) and Graph-ResNet-PE.

    python cv.py --gpus 0,1 --workers 0      prepare the folds, train what is missing (8 runs), print the table
    python cv.py --report                    table only

Fold 0 is the split of the paper (test 4, 8; seed 42; already in runs16). Folds 1 to 4 test the other scans in pairs and
validate on the test pair of the next fold. Settings are those of the paper. An interrupted run resumes when restarted.
Output: runs_cv/<fold>_<model>/ and results16/table_cv.csv. The slices are hard-linked, so the folds take no extra disk space.
"""
import argparse
import csv
import json
import os
import queue
import subprocess
import threading

import numpy as np

from run_all import BASE, cmd

PAIRS = {1: (1, 3), 2: (2, 9), 3: (5, 7), 4: (6, 10)}  # test scans
NEXT = {1: 2, 2: 4, 3: 1, 4: 3}                        # fold whose test pair is used for validation
MODELS = {"eitgt_L4": dict(BASE, layers=4), "graph_resnet_d304_PE": dict(BASE, model="graph_resnet", hidden=304, base_pe=True),
          "noser": dict(BASE, model="noser")}
PAPER = {"eitgt_L4": "eitgt_L4_H8_d128_k16_mse_a0.90", "graph_resnet_d304_PE": "graph_resnet_d304_PE", "noser": "noser"}


def scan(n):
    return int(n[1:4])


def prepare(cache, root):
    import torch
    from tqdm import tqdm
    sp = json.load(open(os.path.join(cache, "splits.json")))
    names = sorted(sp["train"] + sp["val"] + sp["test"])
    if all(os.path.exists(os.path.join(root, f"f{f}", "norm.json")) for f in PAIRS):
        return
    st = {}                                            # per scan: elements, sum x, sum x^2, voltages
    for n in tqdm(names, desc="statistics"):
        d = torch.load(os.path.join(cache, n + ".pt"), weights_only=False)
        x = d.x.double()
        s = st.setdefault(scan(n), [0, 0.0, 0.0, []])
        s[0] += len(x)
        s[1] += float(x.sum())
        s[2] += float((x ** 2).sum())
        s[3].append(d.u.numpy().ravel())
    for f, test in PAIRS.items():
        val = PAIRS[NEXT[f]]
        train = [s for s in sorted(st) if s not in test + val]
        out = os.path.join(root, f"f{f}")
        os.makedirs(out, exist_ok=True)
        for n in names:
            p = os.path.join(out, n + ".pt")
            if not os.path.exists(p):
                os.link(os.path.join(cache, n + ".pt"), p)
        part = {"train": train, "val": list(val), "test": list(test)}
        json.dump({k: [n for n in names if scan(n) in v] for k, v in part.items()} | {"scans": part}, open(os.path.join(out, "splits.json"), "w"), indent=1)
        N, a, b = (sum(st[s][i] for s in train) for i in range(3))
        U = np.vstack([np.array(st[s][3]) for s in train])
        json.dump(dict(x_mean=a / N, x_std=(b / N - (a / N) ** 2) ** 0.5, u_mean=U.mean(0).tolist(), u_std=(U.std(0) + 1e-12).tolist(),
                       y_min=0.5, y_max=1.0), open(os.path.join(out, "norm.json"), "w"))


def report(runs, paper, out):
    rows = []
    for m in MODELS:
        for f in [0, *PAIRS]:
            p = os.path.join(paper, PAPER[m]) if f == 0 else os.path.join(runs, f"f{f}_{m}")
            p = os.path.join(p, "per_sample.csv")
            if not os.path.exists(p):
                print("missing:", p)
                continue
            r = list(csv.DictReader(open(p)))
            for s in sorted({scan(q["name"]) for q in r}):
                v = [q for q in r if scan(q["name"]) == s]
                rows.append(dict(model=m, fold=f, scan=s, n=len(v), rmse=np.mean([float(q["rmse"]) for q in v]), ssim=np.mean([float(q["ssim"]) for q in v])))
    if not rows:
        return
    with open(out, "w", newline="") as g:
        w = csv.DictWriter(g, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    T = {(r["model"], r["scan"]): r for r in rows}
    print(f"\n{'scan':>5} " + " ".join(f"{m:>24}" for m in MODELS) + "   (RMSE / SSIM)")
    for s in range(1, 11):
        print(f"{s:>5} " + " ".join(f"{T[m, s]['rmse']:>15.4f} / {T[m, s]['ssim']:.3f}" if (m, s) in T else f"{'-':>24}" for m in MODELS))
    a, b = "eitgt_L4", "graph_resnet_d304_PE"
    both = [s for s in range(1, 11) if (a, s) in T and (b, s) in T]
    print(f"EIT-GT has the lower RMSE in {sum(T[a, s]['rmse'] < T[b, s]['rmse'] for s in both)} and the higher SSIM in "
          f"{sum(T[a, s]['ssim'] > T[b, s]['ssim'] for s in both)} of {len(both)} scans\nwritten: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--cache", default="cache16")
    ap.add_argument("--folds", default="cache_cv")
    ap.add_argument("--runs", default="runs_cv")
    ap.add_argument("--report", action="store_true")
    a, extra = ap.parse_known_args()                   # anything else (e.g. --workers 0) goes to train.py
    if not a.report:
        prepare(a.cache, a.folds)
        q = queue.Queue()
        for m in ("noser", "eitgt_L4", "graph_resnet_d304_PE"):
            for f in PAIRS:
                if not os.path.exists(os.path.join(a.runs, f"f{f}_{m}", "summary.json")):
                    q.put((f, m))
        print(q.qsize(), "runs to do")
        failed = []

        def worker(pos, gpu):
            while True:
                try:
                    f, m = q.get_nowait()
                except queue.Empty:
                    return
                out = os.path.join(a.runs, f"f{f}_{m}")
                os.makedirs(out, exist_ok=True)
                with open(os.path.join(out, "log.txt"), "a") as log:
                    c = cmd(MODELS[m], out, ["--cache", os.path.join(a.folds, f"f{f}"), "--gpu", gpu, "--tqdm_pos", str(pos), *extra])
                    if subprocess.run(c, stdout=log).returncode:
                        failed.append(out)

        ts = [threading.Thread(target=worker, args=x) for x in enumerate(a.gpus.split(","))]
        [t.start() for t in ts]
        [t.join() for t in ts]
        print("\nfailed runs:", failed or "none")
    report(a.runs, "runs16", os.path.join("results16", "table_cv.csv"))


if __name__ == "__main__":
    main()
