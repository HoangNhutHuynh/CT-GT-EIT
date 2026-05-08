# MATLAB Data-Generation Pipeline

This directory contains the MATLAB scripts used to generate the EIT training dataset
described in the paper. The pipeline converts per-slice CT organ boundary contours into
graph-structured `.mat` files consumed by the Python `EITDataset` loader.

## Directory Layout

```
matlab/
├── mk_custom_model.m    — Build a 2-D EIDORS inverse model from an arbitrary boundary
├── make_data_gnn_ct.m   — Main data-generation script (2-D, per-slice)
├── render_mesh_3d.m     — Auxiliary 3-D mesh visualisation / validation script
└── README.md            — This file
```

## Dependencies

| Tool | Version | Purpose |
|---|---|---|
| [EIDORS](https://eidors3d.sourceforge.net/) | ≥ 3.10 | FEM forward/inverse solver |
| [Netgen](https://ngsolve.org/) | ≥ 6.2 | Mesh generation (called by EIDORS) |
| [iso2mesh](https://iso2mesh.sourceforge.net/) | ≥ 1.9 | 3-D volume-to-mesh (`render_mesh_3d.m` only) |
| MATLAB Image Processing Toolbox | — | `poly2mask`, `imresize3` |

Add EIDORS and iso2mesh to the MATLAB path before running any script:

```matlab
run /path/to/eidors/startup.m
addpath('/path/to/iso2mesh');
```

## Script Descriptions

### `mk_custom_model.m`

Creates a complete EIDORS inverse model (`inv_model` struct) from a custom 2-D
boundary.  Accepts either a simple `[N × 2]` vertex array or a cell array encoding
sub-regions (e.g. thorax + bilateral lungs) for `ng_mk_2d_model`.

```matlab
% Simple circular domain
theta  = linspace(0, 2*pi, 64)';
circle = [cos(theta), sin(theta)];
imdl   = mk_custom_model(circle, 16, 0.08);

% Anatomically conformal thorax with bilateral lungs
thorax = flipud(shape_library('get','adult_male','boundary'));
rlung  = shape_library('get','adult_male','right_lung');
llung  = shape_library('get','adult_male','left_lung');
imdl   = mk_custom_model({thorax, {llung, 2}, {rlung, 3}}, 16, 0.05);
```

### `make_data_gnn_ct.m`  ← **Run this to generate the dataset**

Iterates over a range of CT slices and writes one file pair per slice to `OUTPUT_DIR/raw/`:

| File | Contents |
|---|---|
| `gnn_dataset_<tag>_<id>.mat` | `sigma_true`, `sigma_initial`, `voltage_diff`, `edge_index` |
| `mesh_<tag>_info_<id>.mat`   | `nodes`, `elems` |

**Configuration** — edit the `CONFIGURATION` block at the top of the script:

```matlab
DATA_FILE   = 'ID00009637202177434476278.mat'; % Boundary contour file
OUTPUT_DIR  = 'eidors_gnn_datasets/raw';       % Output path
DATASET_TAG = '7';                             % Filename tag
START_SLICE = 1;   END_SLICE = 5;             % Slice range
N_ELECTRODES = 16;                             % Number of electrodes
SNR_DB       = 80;                             % Noise level (Inf = no noise)
MAX_ELEM_H   = 0.03;                           % FEM mesh resolution
```

**EIT protocol used in the paper:**

```
Injection pattern : Adjacent ('{ad}')
Measurement pattern: Adjacent ('{ad}'), no current measurements
Electrodes        : 16
Injected current  : 1 mA (EIDORS default)
Independent measurements per slice : 208
Contact impedance : z_l = 1 × 10⁻⁴ Ω
Noise             : Additive Gaussian, SNR ≈ 80 dB
```

**Input `.mat` file format** — the boundary file must contain the following cell
arrays (one cell per CT slice):

| Variable | Type | Description |
|---|---|---|
| `all_thorax_boundaries` | `{N × 1}` of `[K × 2]` | Thorax outline (pixels) |
| `all_lung_boundaries`   | `{N × 1}` of `[K × 2]` or cell | Left + right lung |
| `all_heart_boundaries`  | `{N × 1}` of `[K × 2]` or `[]` | Heart |
| `all_trachea_boundaries`| `{N × 1}` of `[K × 2]` or `[]` | Trachea |

The dataset used in the paper was derived from the COVID-19 CT Lung and Infection
Segmentation Dataset (Ma et al., 2020, DOI: 10.5281/zenodo.3757476).

### `render_mesh_3d.m`

Builds a 3-D tetrahedral EIDORS model from the same slice-by-slice boundary data
using iso2mesh.  Used for visual validation of anatomy and electrode placement; not
required for training data generation.

## Typical Workflow

```
1. Extract organ boundary contours from CT DICOM files
        → all_thorax_boundaries, all_lung_boundaries, ...
        → save to <DATA_FILE>.mat

2. Edit CONFIGURATION block in make_data_gnn_ct.m

3. In MATLAB:
        >> run /path/to/eidors/startup.m
        >> run make_data_gnn_ct.m

4. Copy output/raw/*.mat to the Python data directory:
        eit-gt/data/raw/

5. Run Python training:
        $ python train.py --model eit_gt
```

## Output File Format

See [`../data/README.md`](../data/README.md) for the full specification of the
`.mat` files consumed by the Python `EITDataset` loader.

## Known Limitations

- `make_data_gnn_ct.m` processes 2-D slices independently; there is no
  inter-slice continuity constraint on the mesh.
- The dual-graph adjacency (`edge_index`) is computed from shared triangle
  faces and represents an **element-dual graph**, not a node graph.
- Mesh topology varies between slices (different thorax shapes → different FEM
  meshes), so `edge_index` must be stored per sample.
