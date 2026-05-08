%% MAKE_DATA_GNN_CT  Generate graph-structured EIT training data from CT boundaries
%
%  This script produces one pair of .mat files per CT slice:
%    gnn_dataset_<tag>_<id>.mat  — conductivity maps, voltage measurements, graph edges
%    mesh_<tag>_info_<id>.mat    — FEM node coordinates and element connectivity
%
%  Pipeline (per slice)
%  --------------------
%  1. Load pre-extracted organ boundary contours from a .mat file.
%  2. Normalise the thorax boundary and build a conformal 2-D FEM mesh via
%     EIDORS / Netgen (mk_custom_model).
%  3. Assign piecewise-constant conductivity values to create a ground-truth
%     conductivity image (sigma_true).
%  4. Solve the EIT forward problem for the homogeneous and inhomogeneous
%     cases; compute differential voltage measurements.
%  5. Compute a NOSER prior initialisation (sigma_initial).
%  6. Derive the dual-graph adjacency (edge_index) from shared triangle faces.
%  7. Save the graph dataset and the mesh topology.
%
%  Requirements
%  ------------
%  - EIDORS v3.10+  (https://eidors3d.sourceforge.net/)
%    Add the EIDORS startup script to your MATLAB path before running.
%  - mk_custom_model.m  (in the same matlab/ directory)
%
%  Input .mat file
%  ---------------
%  Must contain cell arrays indexed by slice number:
%    all_thorax_boundaries    {N x 1 cell}  [K x 2] boundary vertices (pixels)
%    all_lung_boundaries      {N x 1 cell}  [K x 2] or {cell of K x 2}
%    all_heart_boundaries     {N x 1 cell}  [K x 2] or empty
%    all_trachea_boundaries   {N x 1 cell}  [K x 2] or empty
%
%  Configuration
%  -------------
%  Edit the "CONFIGURATION" section below to set:
%    DATA_FILE    — path to the .mat boundary file
%    OUTPUT_DIR   — root output directory (raw/ sub-folder is created automatically)
%    START_SLICE  — first slice index to process
%    END_SLICE    — last  slice index to process
%    DATASET_TAG  — short string appended to output filenames (e.g. '7')
%    N_ELECTRODES — number of EIT electrodes
%    SNR_DB       — signal-to-noise ratio in dB for additive Gaussian noise
%                   (set to Inf to disable noise)
%    MAX_ELEM_H   — maximum FEM element size passed to ng_mk_2d_model
%
%  Usage
%  -----
%    >> run make_data_gnn_ct.m
%
%  See also: mk_custom_model, mk_stim_patterns, fwd_solve, inv_solve,
%            prior_noser, ng_mk_2d_model

%% =========================================================================
%  CONFIGURATION — edit this section before running
% =========================================================================
clear;

DATA_FILE   = 'ID00009637202177434476278.mat'; % Path to boundary .mat file
OUTPUT_DIR  = 'eidors_gnn_datasets/raw';       % Output directory
DATASET_TAG = '7';                             % Tag appended to filenames

START_SLICE = 1;    % First slice index (1-based)
END_SLICE   = 5;    % Last  slice index (inclusive)

N_ELECTRODES = 16;  % Number of EIT electrodes
SNR_DB       = 80;  % Additive noise SNR in dB (Inf = no noise)
MAX_ELEM_H   = 0.03; % Maximum FEM element size

% Conductivity values (S/m) for each tissue class
COND_BACKGROUND = 1.0;   % Homogeneous background (air-free thorax)
COND_LUNG       = 0.09;  % Lung parenchyma (inflated)
COND_HEART      = 1.50;  % Cardiac muscle
COND_TRACHEA    = 1.20;  % Trachea / large airways

% =========================================================================
%  Setup output directory
% =========================================================================
if exist(OUTPUT_DIR, 'dir')
    fprintf('[make_data_gnn_ct] Removing existing output directory: %s\n', OUTPUT_DIR);
    rmdir(OUTPUT_DIR, 's');
end
mkdir(OUTPUT_DIR);
fprintf('[make_data_gnn_ct] Output directory created: %s\n', OUTPUT_DIR);

% =========================================================================
%  Step 1 — Load boundary data
% =========================================================================
fprintf('[make_data_gnn_ct] Step 1: Loading boundary data from %s ...\n', DATA_FILE);
load(DATA_FILE);  % Expected variables: all_thorax_boundaries, etc.

num_slices_total = numel(all_thorax_boundaries);
fprintf('[make_data_gnn_ct] Found %d slices in dataset.\n', num_slices_total);

% Validate slice range
if START_SLICE < 1 || END_SLICE > num_slices_total || START_SLICE > END_SLICE
    error('make_data_gnn_ct:invalidRange', ...
        'Slice range [%d, %d] is invalid. Must be within [1, %d].', ...
        START_SLICE, END_SLICE, num_slices_total);
end

% =========================================================================
%  Step 2 — Main processing loop
% =========================================================================
fprintf('[make_data_gnn_ct] Step 2: Starting slice processing loop ...\n');
num_slices_to_process = END_SLICE - START_SLICE + 1;
h_waitbar = waitbar(0, 'Starting ...');
n_saved = 0;

for slice_idx = START_SLICE:END_SLICE

    progress      = (slice_idx - START_SLICE + 1) / num_slices_to_process;
    progress_text = sprintf('Processing slice %d / %d', slice_idx, num_slices_total);
    waitbar(progress, h_waitbar, progress_text);

    % ------------------------------------------------------------------
    % 2a. Retrieve boundary contours for this slice
    % ------------------------------------------------------------------
    thorax_raw = all_thorax_boundaries{slice_idx};
    if isempty(thorax_raw)
        fprintf('[make_data_gnn_ct] Slice %d: no thorax boundary, skipping.\n', slice_idx);
        continue;
    end

    lung_contour    = all_lung_boundaries{slice_idx};
    heart_contour   = all_heart_boundaries{slice_idx};    % Bug fix: was {i}
    trachea_contour = all_trachea_boundaries{slice_idx};  % Bug fix: was {i}

    % ------------------------------------------------------------------
    % 2b. Normalise thorax boundary to [-1, 1] centred at its centroid
    % ------------------------------------------------------------------
    thorax_raw  = flipud(double(thorax_raw));
    mean_pos    = mean(thorax_raw, 1);
    max_abs_val = max(abs(thorax_raw - mean_pos), [], 'all');
    thorax      = (thorax_raw - mean_pos) / max_abs_val;

    % Normalise organ contours using the same thorax transform
    lung_norm    = normalise_contour(lung_contour,    mean_pos, max_abs_val);
    heart_norm   = normalise_contour(heart_contour,   mean_pos, max_abs_val);
    trachea_norm = normalise_contour(trachea_contour, mean_pos, max_abs_val);

    % ------------------------------------------------------------------
    % 2c. Build EIDORS inverse model on this slice geometry
    % ------------------------------------------------------------------
    try
        imdl = mk_custom_model(thorax, N_ELECTRODES, MAX_ELEM_H);
        fmdl = imdl.fwd_model;
        fmdl.stimulation = mk_stim_patterns(N_ELECTRODES, 1, '{ad}', '{ad}', ...
                                             {'no_meas_current', 'no_rotate_meas'}, 1);
    catch ME
        fprintf('[make_data_gnn_ct] Slice %d: model build failed (%s). Skipping.\n', ...
                slice_idx, ME.message);
        continue;
    end

    % ------------------------------------------------------------------
    % 2d. Compute element centres for polygon-in-polygon tests
    % ------------------------------------------------------------------
    nodes       = fmdl.nodes;
    elems       = fmdl.elems;
    elem_centers = (nodes(elems(:,1),:) + nodes(elems(:,2),:) + nodes(elems(:,3),:)) / 3;
    num_elems   = size(elems, 1);

    % ------------------------------------------------------------------
    % 2e. Build ground-truth conductivity image
    % ------------------------------------------------------------------
    img_homo   = mk_image(imdl, COND_BACKGROUND);
    img_target = img_homo;

    img_target = assign_conductivity(img_target, elem_centers, ...
                                     lung_norm,    COND_LUNG);
    img_target = assign_conductivity(img_target, elem_centers, ...
                                     heart_norm,   COND_HEART);
    img_target = assign_conductivity(img_target, elem_centers, ...
                                     trachea_norm, COND_TRACHEA);

    sigma_true = img_target.elem_data;

    % ------------------------------------------------------------------
    % 2f. Forward solve — homogeneous and inhomogeneous
    % ------------------------------------------------------------------
    vh = fwd_solve(img_homo);
    vi = fwd_solve(img_target);
    dv = vi.meas - vh.meas;

    % Additive Gaussian noise
    if isfinite(SNR_DB)
        noise_std       = std(dv) * 10^(-SNR_DB / 20);
        voltage_diff    = dv + noise_std * randn(size(dv));
    else
        voltage_diff    = dv;
    end

    % ------------------------------------------------------------------
    % 2g. NOSER prior initialisation
    % ------------------------------------------------------------------
    imdl.hyperparameter.value = 0.05;
    imdl.RtR_prior            = @prior_noser;
    img_reconstructed         = inv_solve(imdl, vh, vi);
    sigma_initial             = img_reconstructed.elem_data;

    % ------------------------------------------------------------------
    % 2h. Compute dual-graph edge_index from shared triangle faces
    %     Two finite elements are adjacent when they share an edge.
    % ------------------------------------------------------------------
    fprintf('[make_data_gnn_ct]   Computing graph adjacency for slice %d ...\n', slice_idx);

    % Collect all triangle edges; sort node indices so (a,b) == (b,a)
    raw_edges = sort([elems(:,[1,2]); elems(:,[2,3]); elems(:,[3,1])], 2);

    % Identify interior (shared) edges — each appears exactly twice
    [unique_edges, ~, edge_id] = unique(raw_edges, 'rows');
    edge_counts = accumarray(edge_id, 1);
    shared_idx  = find(edge_counts == 2);

    % Map shared edges back to element pairs
    adj_pairs = zeros(length(shared_idx), 2, 'int32');
    for k = 1:length(shared_idx)
        rows = find(ismember(raw_edges, unique_edges(shared_idx(k),:), 'rows'));
        % Each row index encodes the element: row = elem_idx + offset*num_elems
        adj_pairs(k, 1) = mod(rows(1) - 1, num_elems) + 1;
        adj_pairs(k, 2) = mod(rows(2) - 1, num_elems) + 1;
    end

    % Directed edge_index [2, E] — include both directions for undirected graph
    edge_index = [adj_pairs; fliplr(adj_pairs)]';   % [2, 2*E]
    fprintf('[make_data_gnn_ct]   Adjacency done: %d directed edges.\n', size(edge_index, 2));

    % ------------------------------------------------------------------
    % 2i. Save outputs
    % ------------------------------------------------------------------
    % Graph dataset
    dataset              = struct();
    dataset.sigma_true   = sigma_true;
    dataset.sigma_initial = sigma_initial;
    dataset.voltage_diff = voltage_diff;
    dataset.edge_index   = edge_index;
    fname_data = sprintf('gnn_dataset_%s_%04d.mat', DATASET_TAG, slice_idx);
    save(fullfile(OUTPUT_DIR, fname_data), '-struct', 'dataset', '-v7.3');

    % Mesh topology (nodes + elements)
    mesh_info       = struct();
    mesh_info.nodes = fmdl.nodes;
    mesh_info.elems = fmdl.elems;
    fname_mesh = sprintf('mesh_%s_info_%04d.mat', DATASET_TAG, slice_idx);
    save(fullfile(OUTPUT_DIR, fname_mesh), '-struct', 'mesh_info', '-v7.3');

    n_saved = n_saved + 1;
    fprintf('[make_data_gnn_ct] Slice %d saved: %s | %s\n', ...
            slice_idx, fname_data, fname_mesh);
end

close(h_waitbar);
fprintf('[make_data_gnn_ct] Done. %d / %d slices saved to: %s\n', ...
        n_saved, num_slices_to_process, OUTPUT_DIR);

% =========================================================================
%  Quick visual check — display the last successfully processed slice
% =========================================================================
if n_saved > 0
    figure('Name', 'EIT-GT data check (last processed slice)');

    subplot(2, 2, 1);
    show_fem(img_target);
    title(sprintf('Ground-truth conductivity (slice %d)', slice_idx));
    axis equal off;

    subplot(2, 2, 2);
    show_fem(img_reconstructed);
    title('NOSER initialisation (\sigma_{initial})');
    axis equal off;

    subplot(2, 2, 3);
    plot(vi.meas, 'b-');  hold on;
    plot(vh.meas, 'r--');
    title('Boundary voltage measurements');
    legend('v_{inhomo}', 'v_{homo}', 'Location', 'best');
    xlabel('Measurement index');
    ylabel('Voltage (V)');
    grid on;

    subplot(2, 2, 4);
    plot(voltage_diff, 'k-');
    title('Differential voltage (\Deltav)');
    xlabel('Measurement index');
    ylabel('\Delta V (V)');
    grid on;
end

% =========================================================================
%  Local helper functions
% =========================================================================

function c_norm = normalise_contour(c_raw, mean_pos, scale)
%NORMALISE_CONTOUR  Apply the same affine normalisation as the thorax.
%   c_raw    — [K x 2] raw pixel coordinates, or cell array of such arrays
%   mean_pos — [1 x 2] centroid of the thorax (pixels)
%   scale    — scalar, max-abs deviation of the thorax (pixels)
%   c_norm   — normalised contour, same type/shape as c_raw

    if isempty(c_raw)
        c_norm = [];
        return;
    end
    if iscell(c_raw)
        c_norm = cellfun(@(c) safe_norm(c, mean_pos, scale), c_raw, ...
                         'UniformOutput', false);
    else
        c_norm = safe_norm(c_raw, mean_pos, scale);
    end
end

function c = safe_norm(c, mean_pos, scale)
    if ~isempty(c)
        c = (double(c) - mean_pos) / scale;
    end
end


function img_out = assign_conductivity(img_in, elem_centers, organ_contours, sigma_val)
%ASSIGN_CONDUCTIVITY  Paint conductivity value onto FEM elements inside a contour.
%
%   img_in         — EIDORS image struct
%   elem_centers   — [E x 2] centroids of all FEM elements
%   organ_contours — [K x 2] normalised contour, cell of such arrays, or []
%   sigma_val      — scalar conductivity value to assign
%
%   img_out        — updated EIDORS image struct

    img_out   = img_in;
    num_elems = size(elem_centers, 1);
    mask      = false(num_elems, 1);

    if isempty(organ_contours)
        return;
    end

    % Normalise to cell array for uniform handling
    if ~iscell(organ_contours)
        contour_list = {organ_contours};
    else
        contour_list = organ_contours;
    end

    for j = 1:numel(contour_list)
        c = contour_list{j};
        if ~isempty(c) && size(double(c), 1) >= 3
            mask = mask | inpolygon(elem_centers(:,1), elem_centers(:,2), ...
                                    c(:,1), c(:,2));
        end
    end

    img_out.elem_data(mask) = sigma_val;
end
