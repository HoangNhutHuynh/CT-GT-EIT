# EIT-GT: learned refinement of one-step lung EIT images (code, splits, weights, results)

Code for the revised manuscript "CT-informed graph transformer for two-dimensional lung EIT reconstruction on thorax-fitted meshes". It replaces the code published with the first submission, whose numbers are withdrawn. The complete archive with all trained weights, and the simulated data, will be on Figshare https://doi.org/10.6084/m9.figshare.35492680.v2.

## Contents

| Path | What it is |
|---|---|
| `prepare_data.py` | EIDORS `.mat` files to cached graphs, split by CT scan, normalization |
| `eitgt.py` | dataset, EIT-GT, Graph-ResNet, Graph U-Net, loss, SSIM |
| `train.py`, `run_all.py` | one training run; all runs of the paper |
| `evaluate.py`, `analyze.py` | test metrics, tables |
| `robustness.py` | test slices simulated again with a separate mesh, noise, displaced electrodes and other conductivity values; total variation |
| `robustness_ten_scans.py` | the same test on slices of all ten scans, each with networks that had not seen the scan (Fig. 5) |
| `area_weighted.py` | RMSE weighted by area on the original meshes |
| `outline_check.py` | part of each thorax outline that lies on the border of the CT image |
| `tune_classical.py`, `results16/tune_classical_results.csv` | regularization of the one-step image and weight of total variation, chosen on validation slices |
| `cv.py`, `cv_threshold.py` | training and test with every scan held out once; thresholded one-step image for the same folds (Table 2) |
| `pig_eit.py`, `pig_checks.py`, `pig_control.py` | porcine PEEP recordings: mesh, forward model, one-step image, networks (Fig. 6); amplitude test and 21-frame check; control simulation with 20 realizations of noise. Second recording: `--get if_data_2003/p1130122.get --stride 6 --scale 0.2` |
| `render_3d.py`, `view3d.m` | 3D view of the CT anatomy (Fig. 1a-c); stacked 2D reconstructions (not used in the paper) |
| `make_supp_figures.py` | images for each loss weight (Fig. 4f), error against slice number (earlier version of Fig. 3b-e) and a CT overview figure |
| `test_eitgt.py` | quick self-checks on the CPU |
| `mk_custom_model.m`, `Parallel_make_data_nii.m` | EIDORS mesh and data generation, see the note below |
| `pack_data.py`, `unpack_data.py` | one file per CT scan with everything that training and evaluation need, and back to a cache folder |
| `cache16/` | `splits.json`, `norm.json`, `index.csv`, `data_audit.json` |
| `runs16/<run>/` | `config.json`, `history.csv`, `summary.json`, results per slice. Weights (`best.pt`) are included for the three runs of EIT-GT with 4 blocks and of Graph-ResNet-PE; the others are in the Zenodo archive |
| `runs_cv/<fold>_<model>/` | cross-validation: the same files; the weights are in the Zenodo archive |
| `results16/` | results behind the tables and figures: `table2_per_scan.csv` (Table 2), `robustness_ten_scans.csv` (Fig. 5), `area_weighted*.csv` (values weighted by area), porcine recordings and control simulation |

Run names: `eitgt_L<blocks>_H<heads>_d<features>_k<encoding vectors>_mse_a<alpha>`; `_noPE` no positional encoding, `_noNOSER` no one-step image, `_PE` Graph-ResNet with encoding, `_s1`, `_s2` further random seeds (no suffix: seed 42).

## Requirements

Python 3.10 or later. Install PyTorch for your system first (https://pytorch.org, CUDA for training), then

    pip install -r requirements.txt

The MATLAB files need EIDORS 3.12. Set `EIDORS_PATH` in `Parallel_make_data_nii.m` first. Note that this script deletes its output folder (`output_dir`) before it writes to it.

## Use

    python test_eitgt.py
    python prepare_data.py --raw <folder with the .mat files> --out cache16
    python run_all.py --gpus 0,1 --workers 0
    python evaluate.py --gpu 0
    python analyze.py
    python cv.py --gpus 0,1 --workers 0
    python cv_threshold.py
    python robustness.py --every 5 --gpu 0
    python robustness_ten_scans.py
    python area_weighted.py --data <folder with scan_01.npz ... scan_10.npz>
    python outline_check.py
    python pig_eit.py --gpu 0 --scale 0.2 --out results16/pig_injury_scale0p2
    python pig_control.py

`evaluate.py` needs the cached graphs and the weights of all runs, so take the weights from the Zenodo archive first. `robustness.py` and `pig_eit.py` work with the weights in this repository. `run_all.py` skips runs that have a `summary.json`; delete `runs16` to train from scratch.

## Data

- Simulated data of the main experiment: `scan_01.npz` ... `scan_10.npz` in the Zenodo record (difference voltages, one-step images, true conductivity, element graphs, 16 encoding vectors and pixel maps of all 1,840 slices). `python unpack_data.py <folder> cache16` turns them into the cache folder that training and evaluation read; the first steps with the `.mat` files are then not needed. The two runs with 32 and 64 encoding vectors are the exception: only 16 vectors are stored, and `laplacian_pe()` in `prepare_data.py` computes the others from the element graph.
- The contours `Covid/scan_*_all_slices.mat`, needed by `robustness.py`, `robustness_ten_scans.py` and `tune_classical.py`, are in the Zenodo archive.
- Both are derived from the CT scans and labels of the COVID-19 CT Lung and Infection Segmentation Dataset, https://doi.org/10.5281/zenodo.3757476 (Ma et al.). Please cite that data set when you use them. Its page states CC BY 4.0 and its data paper (arXiv:2004.12537) CC BY-NC-SA; use the derived files under CC BY-NC-SA 4.0 to be safe.
- Porcine recordings (`if_data_2003`, Frerichs et al. 2003) and piglet outline (`CT2.mat`, CT courtesy of Marc Bodenstein, Mainz): EIDORS website, not included here. Place both beside `pig_eit.py`.

## Known gaps

- `Parallel_make_data_nii.m` is set to 32 electrodes. The exact script that wrote the 16-electrode data set of the paper was not found. The data set itself is archived. The 16-electrode voltages and one-step images of two slices were reproduced to a relative error below 1e-10 with an independent Python implementation of the equations in Methods.
- The simulation script skips the infected region of slices for which a single contour was stored (a plain matrix instead of a cell array in `Covid/scan_*_all_slices.mat`). 812 of the 1,130 labeled slices have the region in the simulated map. Voltages and true images agree.
- Reciprocal voltages agree to a relative difference below 1e-8 in all 1,840 slices, so the stored voltages contain no noise.
- The archived data do not contain the node coordinates of the original meshes. The outlines of all slices are in `Covid/scan_*_all_slices.mat`.
- In 953 of the 1,840 slices the CT image cuts off part of the body, so that the outline has a straight edge on the image border (`results16/outline_at_image_border.csv`).
- Conductivity values are idealized (background 1.0, lung 0.8, labeled infection 0.5), no noise was added, and one mesh was used for simulation and reconstruction. `robustness.py` and `robustness_ten_scans.py` test the trained networks away from these conditions.
