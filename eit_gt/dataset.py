"""
PyTorch Geometric dataset for EIT inverse-problem reconstruction.

Each sample corresponds to one 2-D axial slice and contains:
    - x            : NOSER conductivity prior, shape [N_elem, 1]
    - edge_index   : FEM mesh graph connectivity, shape [2, N_edges]
    - y            : ground-truth conductivity map, shape [N_elem]
    - u            : boundary voltage measurements, shape [1, 208]
    - nodes        : FEM node coordinates, shape [N_nodes, 2]
    - elems        : triangular element node indices, shape [N_elem, 3]
    - pe           : Laplacian positional encoding (added at runtime), shape [N_elem, k]

Raw data lives in <root>/raw/ as paired .mat files:
    gnn_dataset_<id>.mat   — measurements and conductivity
    mesh_info_<id>.mat     — mesh topology
"""

import os
import re
from typing import List, Optional

import numpy as np
import h5py
import torch
from tqdm import tqdm
from torch_geometric.data import Dataset, Data


class EITDataset(Dataset):
    """
    PyG Dataset loading paired EIT measurement and FEM mesh files.

    Directory layout expected under ``root``:

        root/
        ├── raw/
        │   ├── gnn_dataset_<id>.mat
        │   └── mesh_info_<id>.mat
        └── processed/           (auto-created)

    The dataset automatically matches each ``gnn_dataset_<id>.mat`` to its
    corresponding mesh file using flexible naming patterns to handle minor
    naming inconsistencies across datasets.

    Args:
        root: Root directory containing the ``raw/`` sub-folder.
        transform: Optional per-sample transform applied at load time.
        pre_transform: Optional transform applied once during processing.
    """

    def __init__(
        self,
        root: str,
        transform=None,
        pre_transform=None,
    ) -> None:
        super().__init__(root, transform, pre_transform)

    # ------------------------------------------------------------------
    # PyG interface
    # ------------------------------------------------------------------

    @property
    def raw_dir(self) -> str:
        return os.path.join(self.root, "raw")

    @property
    def raw_file_names(self) -> List[str]:
        if not os.path.exists(self.raw_dir):
            return []
        return sorted(
            f for f in os.listdir(self.raw_dir) if f.startswith("gnn_dataset")
        )

    @property
    def processed_file_names(self) -> List[str]:
        return [
            f"data_{os.path.splitext(fname)[0]}.pt"
            for fname in self.raw_file_names
        ]

    def len(self) -> int:
        return len(self.raw_file_names)

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------

    def process(self) -> None:
        """Convert raw .mat pairs to PyG Data objects and cache as .pt files."""
        for idx, raw_path in enumerate(
            tqdm(self.raw_paths, desc="Processing EIT dataset")
        ):
            save_path = os.path.join(
                self.processed_dir, self.processed_file_names[idx]
            )
            if os.path.exists(save_path):
                continue  # already processed

            try:
                file_name = os.path.basename(raw_path)
                file_id = self._extract_id(file_name)
                if file_id is None:
                    print(f"[skip] Cannot parse ID from {file_name}")
                    continue

                mesh_path = self._find_mesh_file(file_id)
                if mesh_path is None:
                    print(f"[skip] No mesh file found for ID={file_id}")
                    continue

                data = self._build_data(raw_path, mesh_path)
                torch.save(data, save_path)

            except Exception as exc:
                print(f"[error] {os.path.basename(raw_path)}: {exc}")

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def get(self, idx: int) -> Data:
        """Return the processed Data object for sample ``idx``."""
        path = os.path.join(
            self.processed_dir, self.processed_file_names[idx]
        )
        return torch.load(path, weights_only=False)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_id(filename: str) -> Optional[str]:
        match = re.search(r"gnn_dataset_(.*)\.mat", filename)
        return match.group(1) if match else None

    def _find_mesh_file(self, file_id: str) -> Optional[str]:
        """Try several naming conventions to locate the mesh .mat file."""
        candidates = [f"mesh_info_{file_id}.mat"]
        if "_" in file_id:
            prefix, suffix = file_id.split("_", 1)
            candidates.append(f"mesh_{prefix}_info_{suffix}.mat")

        for fname in candidates:
            path = os.path.join(self.raw_dir, fname)
            if os.path.exists(path):
                return path
        return None

    @staticmethod
    def _build_data(raw_path: str, mesh_path: str) -> Data:
        """Load a .mat pair and return a PyG Data object."""
        with h5py.File(mesh_path, "r") as f:
            nodes = torch.from_numpy(f["nodes"][:].astype(np.float32))
            elems = torch.from_numpy(f["elems"][:].astype(np.int64)) - 1
            # Ensure shapes [N_nodes, 2] and [N_elem, 3]
            if nodes.shape[0] == 2:
                nodes = nodes.T
            if elems.shape[0] == 3:
                elems = elems.T

        with h5py.File(raw_path, "r") as f:
            y = torch.from_numpy(f["sigma_true"][:]).float().squeeze()
            u = torch.from_numpy(f["voltage_diff"][:]).float().squeeze()
            x = torch.from_numpy(f["sigma_initial"][:]).float().view(-1, 1)
            edge_index = torch.from_numpy(f["edge_index"][:]).long() - 1
            if edge_index.shape[0] != 2:
                edge_index = edge_index.T

        return Data(
            x=x,
            edge_index=edge_index,
            y=y,
            u=u.unsqueeze(0),   # [1, 208]
            nodes=nodes,
            elems=elems,
        )
