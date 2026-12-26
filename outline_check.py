"""
Part of the thorax outline that lies on the border of the CT image, where the image cuts off the body (Methods, "Meshes and conductivity values").

    python outline_check.py        needs Covid/scan_*_all_slices.mat and cache16/splits.json; writes results16/outline_at_image_border.csv
"""
import csv
import json

import numpy as np
import scipy.io as sio

split = json.load(open("cache16/splits.json"))
rows, mats = [], {}
for name in sorted(split["train"] + split["val"] + split["test"]):
    s = int(name[1:4])
    if s not in mats:
        mats[s] = sio.loadmat(f"Covid/scan_{s - 1:03d}_all_slices.mat")["all_thorax_boundaries"]
    o = mats[s][0, int(name[5:]) - 1]
    while o.dtype == object:
        o = o.ravel()[0]
    o = o.astype(float)
    q = np.roll(o, -1, 0)
    length = np.linalg.norm(q - o, axis=1)
    border = sum(length[(abs(o[:, a] - e) <= 1.01) & (abs(q[:, a] - e) <= 1.01)].sum() for a in (0, 1) for e in (0, 511))   # images have 512 x 512 pixels
    rows.append(dict(name=name, scan=s, outline_px=round(length.sum(), 2), on_image_border_px=round(border, 2)))
with open("results16/outline_at_image_border.csv", "w", newline="") as h:
    w = csv.DictWriter(h, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
share = [r["on_image_border_px"] / r["outline_px"] for r in rows if r["on_image_border_px"] > 0]
print(f"{len(share)} of {len(rows)} slices; median share of the outline {np.median(share):.3f}")
