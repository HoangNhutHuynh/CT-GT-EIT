"""cache16/*.pt -> one compressed file per CT scan, with everything that training and evaluation need (first 16 encoding vectors).

    python pack_data.py <cache folder> <output folder> [scan ...]          needs numpy only

Keys of scan_XX.npz (S slices, N elements in all): name [S], n_elem [S], n_pair [S], voltage [S,208] (difference voltages), one_step [N]
(conductivity change), conductivity [N], pairs [2, ...] (elements that share an edge, each pair once), encoding [N,16], pixel_to_element
[S,16384] (128 x 128 grid, -1 outside the body). unpack_data.py turns the files back into a cache folder.
"""
import csv
import os
import sys
import zipfile

import numpy as np

TYPES = {"x": ("0", "<f4"), "edge": ("1", "<i8"), "y": ("2", "<f4"), "u": ("3", "<f4"), "pe": ("4", "<f2"), "rast": ("5", "<i4")}

src, out = sys.argv[1:3]
scans = [int(s) for s in sys.argv[3:]] or range(1, 11)
os.makedirs(out, exist_ok=True)
names = sorted(r["name"] for r in csv.DictReader(open(os.path.join(src, "index.csv"))) if os.path.exists(os.path.join(src, r["name"] + ".pt")))
for scan in scans:
    d = {k: [] for k in TYPES}
    sel = [n for n in names if int(n[1:4]) == scan]
    for n in sel:
        z = zipfile.ZipFile(os.path.join(src, n + ".pt"))
        a = {k: np.frombuffer(z.read(f"{n}/data/{i}"), t) for k, (i, t) in TYPES.items()}
        N = len(a["x"])
        e = a["edge"].reshape(2, -1)
        h = e[:, e[0] < e[1]]
        f = np.hstack([h, h[::-1]])
        assert len(a["y"]) == N and len(a["u"]) == 208 and a["rast"].max() < N <= 32767 and (f[:, np.lexsort((f[1], f[0]))] == e).all(), n
        a["edge"], a["pe"] = h.astype("i2"), a["pe"].reshape(-1, N).T[:, :16]   # stored column by column (eigsh returns Fortran order)
        assert abs((a["pe"].astype("f8") ** 2).sum(0) - 1).max() < 1e-2, n       # eigenvectors have unit length
        for k in d:
            d[k].append(a[k])
    path = os.path.join(out, f"scan_{scan:02d}.npz")
    np.savez_compressed(path, name=np.array(sel), n_elem=np.array([len(v) for v in d["x"]], "i4"), n_pair=np.array([v.shape[1] for v in d["edge"]], "i4"),
                        voltage=np.stack(d["u"]), one_step=np.concatenate(d["x"]), conductivity=np.concatenate(d["y"]), pairs=np.hstack(d["edge"]),
                        encoding=np.concatenate(d["pe"]), pixel_to_element=np.stack(d["rast"]).astype("i2"))
    print(f"scan {scan}: {len(sel)} slices, {os.path.getsize(path) / 1e6:.0f} MB", flush=True)
