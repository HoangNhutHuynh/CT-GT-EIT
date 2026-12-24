"""
Thresholded one-step image for every scan, next to the cross-validation (Table S6). Needs cache16/*.pt and results16/table_cv.csv.

    python cv_threshold.py        CPU, a few minutes

For each fold of cv.py the threshold with the lowest RMSE on the validation scans is applied to the test scans.
Output: results16/table_cv_threshold.csv
"""
import csv
import glob
import os

import numpy as np
import torch
from torch_geometric.data import Batch, Data
from tqdm import tqdm

from cv import NEXT, PAIRS
from eitgt import per_sample_metrics

TH = [round(0.82 + 0.02 * i, 2) for i in range(9)]
FOLDS = [((3, 9), (4, 8))] + [(PAIRS[NEXT[f]], PAIRS[f]) for f in PAIRS]  # (validation, test) scans; first: split of the paper


def main(cache="cache16", out="results16/table_cv_threshold.csv"):
    m = {}                                             # (scan, threshold) -> [(rmse, ssim), ...]
    for f in tqdm(sorted(glob.glob(os.path.join(cache, "s*.pt")))):
        d = torch.load(f, weights_only=False)
        x = 1 + d.x.view(-1)                           # one-step image
        img = [torch.where(x < t, 0.8, 1.0) for t in TH]
        b = Batch.from_data_list([Data(x=d.x, y=d.y, rast=d.rast)] * len(TH))
        r = per_sample_metrics(torch.cat(img), b, 0.5, 1.0)
        for i, t in enumerate(TH):
            m.setdefault((int(os.path.basename(f)[1:4]), t), []).append((float(r["rmse"][i]), float(r["ssim"][i])))
    rows = []
    for val, test in FOLDS:
        t = min(TH, key=lambda t: np.mean([v[0] for s in val for v in m[s, t]]))
        rows += [dict(scan=s, n=len(m[s, t]), threshold=t, rmse=np.mean([v[0] for v in m[s, t]]), ssim=np.mean([v[1] for v in m[s, t]])) for s in test]
    rows.sort(key=lambda r: r["scan"])
    with open(out, "w", newline="") as g:
        w = csv.DictWriter(g, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(*rows, sep="\n")


if __name__ == "__main__":
    main()
