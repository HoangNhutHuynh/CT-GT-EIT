"""One compressed file per CT scan -> cache folder with one .pt file per slice, as prepare_data.py writes it.

    python unpack_data.py <folder with scan_01.npz ... scan_10.npz> cache16

splits.json, norm.json and index.csv must already lie in the cache folder (they are in this archive). Only the first 16 encoding vectors
are stored; runs with 32 or 64 vectors need laplacian_pe() of prepare_data.py.
"""
import glob
import os
import sys

import numpy as np
import torch
from torch_geometric.data import Data

src, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
for path in sorted(glob.glob(os.path.join(src, "scan_*.npz"))):
    z = np.load(path)
    x, y, pairs, pe = z["one_step"], z["conductivity"], z["pairs"].astype("i8"), z["encoding"]
    e0 = p0 = 0
    for i, name in enumerate(z["name"]):
        e1, p1 = e0 + z["n_elem"][i], p0 + z["n_pair"][i]
        h = pairs[:, p0:p1]
        e = np.hstack([h, h[::-1]])                                          # both directions, in the order of prepare_data.py
        torch.save(Data(x=torch.from_numpy(x[e0:e1].copy()).view(-1, 1), y=torch.from_numpy(y[e0:e1].copy()),
                        u=torch.from_numpy(z["voltage"][i].copy()).view(1, -1), edge_index=torch.from_numpy(e[:, np.lexsort((e[1], e[0]))]),
                        pe=torch.from_numpy(pe[e0:e1].copy()), rast=torch.from_numpy(z["pixel_to_element"][i].astype("i4")).view(1, -1),
                        scan=int(name[1:4]), slice=int(name[5:])), os.path.join(out, f"{name}.pt"))
        e0, p0 = e1, p1
    print(path, len(z["name"]), "slices")
