# EIT-GT: CT-Informed Graph Transformer for Anatomy-Aware Lung EIT Reconstruction

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyG-2.4%2B-green.svg)](https://pyg.org/)

Official implementation of:

> **CT-Informed Graph Transformer for Anatomy-Aware Lung EIT Reconstruction on Conformal FEM Meshes**  
> Hoang Nhut Huynh, Quoc Tuan Nguyen Diep, Thanh Ven Huynh, Congo Tak Shing Ching, Trung Nghia Tran  
> *Scientific Reports*, 2026  
> [[Paper]](https://doi.org/XXXXXXXX) &nbsp;|&nbsp; [[Dataset]](https://doi.org/10.5281/zenodo.3757476)

---

## Overview

EIT-GT is a graph-transformer framework for lung electrical impedance tomography (EIT) reconstruction on **anatomically conformal finite-element method (FEM) meshes** derived from CT segmentations. Unlike conventional deep learning approaches that rasterize conductivity onto regular pixel grids, EIT-GT operates natively on the unstructured FEM mesh and integrates three complementary inputs:

- **Physics-based NOSER initialization** — constrains the solution space to physically plausible conductivity distributions.
- **Boundary voltage measurements** — the primary data signal from the EIT hardware.
- **Laplacian eigenvector positional encodings** — endow the permutation-invariant transformer with a global description of mesh topology.

Stacked multi-head self-attention encoder blocks model long-range spatial dependencies across the entire mesh in a single pass, which is critical for anatomically complex thoracic geometries.

```
CT segmentation
      │
      ▼
Conformal FEM mesh ──► Laplacian PE ─────────────────────┐
                                                          │
NOSER reconstruction ──► σ_initial ──► Feature Encoder ──► Transformer ──► σ̂
                                                          │     (L=13)
Boundary voltages ────► V_meas ─────────────────────────┘
```

---

## Repository Structure

```
eit-gt/
├── eit_gt/
│   ├── config.py          # Centralised hyperparameters
│   ├── dataset.py         # EITDynamicMeshDataset (PyG)
│   ├── losses.py          # HybridMSESSIMLoss, L1SSIMLoss
│   ├── models/
│   │   ├── eit_gt.py      # EIT-GT graph-transformer (proposed)
│   │   └── baselines.py   # GraphSAGE / Improved SAGE / GAT baselines
│   └── utils/
│       └── visualization.py
├── train.py               # Training entry point
├── evaluate.py            # Standalone evaluation
├── data/
│   └── README.md          # Data format specification
├── requirements.txt
└── LICENSE
```

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/eit-gt.git
cd eit-gt
pip install -r requirements.txt
```

> **Note:** Install PyTorch and PyTorch Geometric matching your CUDA version first.  
> See [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

---

## Data Preparation

Training data is derived from the publicly available COVID-19 thoracic CT dataset:

```
@dataset{jun2020covid,
  title  = {COVID-19 CT Lung and Infection Segmentation Dataset},
  author = {Jun, Ma and others},
  year   = {2020},
  doi    = {10.5281/zenodo.3757476}
}
```

Expected directory layout:

```
data/
└── raw/
    ├── gnn_dataset_<id>.mat      # EIT measurements + ground-truth conductivity
    └── mesh_info_<id>.mat        # FEM mesh topology (nodes, elements)
```

See [`data/README.md`](data/README.md) for the full `.mat` field specification.

---

## Training

### EIT-GT (proposed method)

```bash
python train.py --model eit_gt --epochs 200 --batch_size 32 --lr 1e-3
```

### GNN baselines

```bash
# GraphSAGE (basic)
python train.py --model sage --epochs 200

# Improved SAGE with BatchNorm + residual connections
python train.py --model improved --epochs 200

# Graph Attention Network
python train.py --model gat --epochs 200
```

### Full option list

```bash
python train.py --help
```

Key arguments:

| Argument | Default | Description |
|---|---|---|
| `--model` | `eit_gt` | Model type: `eit_gt`, `sage`, `improved`, `gat` |
| `--data_dir` | `data` | Root directory containing `raw/` |
| `--epochs` | `200` | Number of training epochs |
| `--batch_size` | `32` | Batch size |
| `--lr` | `1e-3` | Initial learning rate |
| `--hidden_dim` | `128` | Hidden feature dimension |
| `--num_layers` | `13` | Number of transformer / GNN layers |
| `--alpha` | `0.90` | Hybrid loss weight (MSE fraction) |
| `--k_pe` | `16` | Laplacian PE dimension |
| `--seed` | `42` | Random seed |
| `--device` | `cuda` | Device (`cuda` or `cpu`) |

---

## Evaluation

Evaluate a saved checkpoint on the test split:

```bash
python evaluate.py --model eit_gt --checkpoint checkpoints/best_model.pth --data_dir data
```

Reported metrics: SSIM, MS-SSIM, MAE, RMSE, PSNR (dB).

---

## Results

Performance on the held-out test set (230 slices). Best result per column in **bold**.

| Model | SSIM ↑ | MS-SSIM ↑ | MAE ↓ | RMSE ↓ | PSNR (dB) ↑ |
|---|---|---|---|---|---|
| Laplace | 0.697 ± 0.234 | 0.681 ± 0.124 | 0.252 ± 0.206 | 0.317 ± 0.195 | 9.7 ± 4.1 |
| NOSER | 0.731 ± 0.253 | 0.733 ± 0.141 | 0.200 ± 0.228 | 0.258 ± 0.210 | 11.8 ± 4.3 |
| Graph-UNet | 0.887 ± 0.065 | 0.860 ± 0.087 | 0.0037 ± 0.0026 | 0.0137 ± 0.0085 | 37.3 ± 3.1 |
| Graph-ResNet | 0.927 ± 0.065 | 0.912 ± 0.076 | 0.0040 ± 0.0038 | 0.0144 ± 0.0110 | 36.8 ± 3.5 |
| **EIT-GT (ours)** | **0.931 ± 0.060** | **0.921 ± 0.067** | **0.0030 ± 0.0029** | **0.0117 ± 0.0083** | **38.65 ± 3.1** |

Wilcoxon signed-rank test vs. Graph-ResNet (*n* = 230): SSIM *p* = 0.023, MS-SSIM *p* = 0.008, RMSE *p* = 9.6 × 10⁻⁵.

---

## Citation

If this work is useful to your research, please cite:

```bibtex
@article{huynh2026eitgt,
  title   = {CT-Informed Graph Transformer for Anatomy-Aware Lung {EIT}
             Reconstruction on Conformal {FEM} Meshes},
  author  = {Huynh, Hoang Nhut and Nguyen Diep, Quoc Tuan and
             Huynh, Thanh Ven and Ching, Congo Tak Shing and Tran, Trung Nghia},
  journal = {Scientific Reports},
  year    = {2026},
  doi     = {10.XXXX/XXXXXXX}
}
```

---

## License

This project is released under the [MIT License](LICENSE).  
The COVID-19 CT dataset used for training is subject to its original license at [zenodo.3757476](https://doi.org/10.5281/zenodo.3757476).

---

## Acknowledgements

This research is partially supported by the National Science and Technology Council, Taiwan (NSTC 114-2221-E-005-034-) and Ho Chi Minh City University of Technology (HCMUT), VNU-HCM.
