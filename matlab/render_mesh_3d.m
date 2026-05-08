%% RENDER_MESH_3D  Build a labelled 3-D FEM mesh from multi-slice CT organ boundaries
%
%  This script assembles a full 3-D thoracic finite-element model with per-region
%  labels (thorax / lungs / infection foci) from 2-D organ boundary contours
%  extracted slice-by-slice from a CT volume.
%
%  Pipeline
%  --------
%  1. Load per-slice organ boundary contours.
%  2. Rasterise contours onto a binary volume with region labels.
%  3. Convert the labelled volume to a tetrahedral FEM mesh using iso2mesh.
%  4. Merge per-region meshes and assign tissue labels.
%  5. Build an EIDORS fwd_model and place surface electrodes.
%  6. Visualise the final model.
%  7. Clean up temporary Netgen/Gmsh files.
%
%  Requirements
%  ------------
%  - EIDORS v3.10+   (https://eidors3d.sourceforge.net/)
%  - iso2mesh v1.9+  (https://iso2mesh.sourceforge.net/)
%    Add iso2mesh to the MATLAB path before running (see Step 0 below).
%
%  Input .mat file
%  ---------------
%  Must contain the following cell arrays, each of length num_slices:
%    all_thorax_boundaries    {N x 1}  [K x 2] boundary pixel coordinates
%    all_rlung_boundaries     {N x 1}  [K x 2] right lung
%    all_llung_boundaries     {N x 1}  [K x 2] left lung
%    all_infection_boundaries {N x 1}  [K x 2] or cell of [K x 2] (multiple foci)
%
%  Configuration
%  -------------
%  Edit the "CONFIGURATION" section below.

%% =========================================================================
%  Step 0 — Setup
% =========================================================================
clear;
clc;

% *** Add iso2mesh to the MATLAB path.  Edit the path below to match your
%     installation directory. ***
% addpath('/path/to/iso2mesh');   % <-- edit this line

% =========================================================================
%  CONFIGURATION
% =========================================================================
DATA_FILE        = 'all_slices_coordinates.mat';  % Input boundary file
N_ELECTRODES     = 16;                             % Electrodes to place on surface
ELECTRODE_RADIUS = 5;                              % Electrode radius (mesh units)
VOLUME_SCALE     = 0.6;                            % Downscale factor for iso2mesh
MAX_VOL_ELEM     = 5;                              % iso2mesh maxvol parameter
ISO_RESOLUTION   = 100;                            % iso2mesh resolution parameter
GLOBAL_REMESH_H  = [];                             % Global remesh maxh ([]=auto)
ELEC_MESH_H      = 0.1;                            % Local maxh at electrode patches

% =========================================================================
%  Step 1 — Load boundary data
% =========================================================================
fprintf('[render_mesh_3d] Step 1: Loading boundary data from %s ...\n', DATA_FILE);
load(DATA_FILE);
num_slices = numel(all_thorax_boundaries);
fprintf('[render_mesh_3d] Found %d slices.\n', num_slices);

% =========================================================================
%  Step 2 — Rasterise contours into a labelled 3-D volume
% =========================================================================
fprintf('[render_mesh_3d] Step 2: Building labelled 3-D volume from contours ...\n');

% Determine the bounding box of the thorax across all slices
all_coords = [];
for i = 1:num_slices
    bnd = all_thorax_boundaries{i};
    if ~isempty(bnd)
        all_coords = [all_coords; double(bnd)]; %#ok<AGROW>
    end
end
min_coords = floor(min(all_coords));
max_coords = ceil(max(all_coords));
img_size_x = max_coords(1) - min_coords(1) + 1;
img_size_y = max_coords(2) - min_coords(2) + 1;

% Coordinate shift helper
shift_coords = @(c) double(c) - min_coords + 1;

% Initialise 3-D label volume (0 = outside / air)
V = zeros(img_size_y, img_size_x, num_slices, 'uint8');

h_waitbar = waitbar(0, 'Rasterising contours ...');
for i = 1:num_slices
    waitbar(i / num_slices, h_waitbar);
    mask_2d = zeros(img_size_y, img_size_x, 'uint8');

    % Label 1 — Thorax (largest region; drawn first)
    thorax = all_thorax_boundaries{i};
    if ~isempty(thorax) && size(thorax, 1) >= 3
        ts = shift_coords(thorax);
        mask_2d(poly2mask(ts(:,1), ts(:,2), img_size_y, img_size_x)) = 1;
    end

    % Label 2 — Right lung (drawn over thorax)
    rlung = all_rlung_boundaries{i};
    if ~isempty(rlung) && size(rlung, 1) >= 3
        rs = shift_coords(rlung);
        mask_2d(poly2mask(rs(:,1), rs(:,2), img_size_y, img_size_x)) = 2;
    end

    % Label 3 — Left lung
    llung = all_llung_boundaries{i};
    if ~isempty(llung) && size(llung, 1) >= 3
        ls = shift_coords(llung);
        mask_2d(poly2mask(ls(:,1), ls(:,2), img_size_y, img_size_x)) = 3;
    end

    % Label 4 — Infection foci (may be multiple contours per slice)
    infections = all_infection_boundaries{i};
    if ~isempty(infections)
        if ~iscell(infections)
            infections = {infections};
        end
        for j = 1:numel(infections)
            contour_j = infections{j};
            if ~isempty(contour_j) && size(contour_j, 1) >= 3
                cjs = shift_coords(contour_j);
                mask_2d(poly2mask(cjs(:,1), cjs(:,2), img_size_y, img_size_x)) = 4;
            end
        end
    end

    V(:, :, i) = mask_2d;
end
close(h_waitbar);
fprintf('[render_mesh_3d] Labelled volume built: [%d x %d x %d].\n', ...
        img_size_y, img_size_x, num_slices);

% Optional: inspect a representative slice
figure('Name', 'Labelled volume — mid-slice check');
imagesc(V(:, :, round(num_slices / 2)));
axis equal tight;
colorbar;
title(sprintf('Labelled mid-slice (slice %d of %d)', round(num_slices / 2), num_slices));

% =========================================================================
%  Step 3 — Volumetric meshing with iso2mesh
% =========================================================================
fprintf('[render_mesh_3d] Step 3: Meshing with iso2mesh (this may take several minutes) ...\n');

% Downsample volume for faster meshing
V_resized = imresize3(V, VOLUME_SCALE, 'nearest');

% --- Mesh each tissue label separately at its isosurface threshold ---
% Threshold values: 0.5 → thorax+above; 1.0005 → lungs+infection; 3.9 → infection only
fprintf('[render_mesh_3d]   Meshing thorax region (label >= 1) ...\n');
[node1, elem1, ~] = v2m(V_resized, 0.5,    MAX_VOL_ELEM, ISO_RESOLUTION);
[node1, elem1]    = meshcheckrepair(node1, elem1, 'meshfix');

fprintf('[render_mesh_3d]   Meshing lung region (label >= 2) ...\n');
[node2, elem2, ~] = v2m(V_resized, 1.0005, MAX_VOL_ELEM, ISO_RESOLUTION);
[node2, elem2]    = meshcheckrepair(node2, elem2, 'meshfix');

fprintf('[render_mesh_3d]   Meshing infection region (label >= 4) ...\n');
[node3, elem3, ~] = v2m(V_resized, 3.9,    MAX_VOL_ELEM, ISO_RESOLUTION);
[node3, elem3]    = meshcheckrepair(node3, elem3, 'meshfix');

% =========================================================================
%  Step 4 — Merge meshes, assign tissue labels, repair
% =========================================================================
fprintf('[render_mesh_3d] Step 4: Merging meshes and assigning tissue labels ...\n');

[merged_nodes, merged_elems] = mergemesh(node1, elem1, node2, elem2, node3, elem3);
[node, elem]                 = meshcheckrepair(merged_nodes, merged_elems, 'meshfix');
elem                         = removedupelem(elem);

% Assign tissue-region labels (column 5 of elem)
n1 = size(elem1, 1);
n2 = size(elem2, 1);
n3 = size(elem3, 1);
tissue_labels = [ones(n1, 1); 2 * ones(n2, 1); 3 * ones(n3, 1)];
% Note: after merging and repair the row count may change; label assignment
% is approximate. For precise labelling, use the mat_idx approach below.

fprintf('[render_mesh_3d]   Merged mesh: %d nodes, %d elements.\n', ...
        size(node, 1), size(elem, 1));

% Quick plot to inspect the merged mesh
figure('Name', 'Merged tetrahedral mesh');
plotmesh(node, elem);
title('Merged mesh (all regions)');

% =========================================================================
%  Step 5 — Build EIDORS forward model and assign material indices
% =========================================================================
fprintf('[render_mesh_3d] Step 5: Building EIDORS forward model ...\n');

fmdl          = eidors_obj('fwd_model', 'Multi-region Thorax 3D');
fmdl.nodes    = node;
fmdl.elems    = elem(:, 1:4);
fmdl.boundary = double(find_boundary(fmdl.elems));

% Assign per-region material indices (approximate — based on original sub-meshes)
elem1(:, 5) = 1;  % Thorax background
elem2(:, 5) = 2;  % Lung tissue
elem3(:, 5) = 3;  % Infection / high-conductivity region
elem_all    = [elem1; elem2; elem3];
labels      = elem_all(:, 5);

% Use mat_idx to map labels to element subsets
fmdl.mat_idx{1} = find(labels == 1);  % Thorax
fmdl.mat_idx{2} = find(labels == 2);  % Lungs
fmdl.mat_idx{3} = find(labels == 3);  % Infection

% =========================================================================
%  Step 6 — Display labelled 3-D model
% =========================================================================
fprintf('[render_mesh_3d] Step 6: Displaying labelled 3-D model ...\n');

figure('Name', 'Labelled 3-D thorax model');
show_fem(fmdl, [1, 1]);
view(-35, 25);
title('Labelled 3-D thorax model');

% Conductivity preview
img          = mk_image(fmdl, 1);      % Thorax background: 1 S/m
img.elem_data(fmdl.mat_idx{2}) = 0.09; % Lung: 0.09 S/m
img.elem_data(fmdl.mat_idx{3}) = 1.30; % Infection: 1.3 S/m

figure('Name', 'Conductivity map preview');
show_fem(img);
title('Conductivity map (S/m)');

% =========================================================================
%  Step 7 — Place surface electrodes
% =========================================================================
fprintf('[render_mesh_3d] Step 7: Placing %d surface electrodes ...\n', N_ELECTRODES);

% Choose Z-level as the median Z-coordinate of boundary nodes
surf_nodes_coords        = fmdl.nodes(unique(fmdl.boundary), :);
chosen_z                 = median(surf_nodes_coords(:, 3));
fprintf('[render_mesh_3d]   Electrode Z-level: %.4f\n', chosen_z);

% elec_pos: [n_elecs_per_plane, spacing_type (0=uniform), z_level]
elec_pos_config = [N_ELECTRODES, 0, chosen_z];

% elec_spec: [radius, 0=circular, local_maxh]
elec_spec = [ELECTRODE_RADIUS, 0, ELEC_MESH_H];

fmdl_with_elecs = place_elec_on_surf(fmdl, elec_pos_config, elec_spec, [], GLOBAL_REMESH_H);
fprintf('[render_mesh_3d]   Electrode placement complete.\n');

% =========================================================================
%  Step 8 — Visualise final model with electrodes
% =========================================================================
fprintf('[render_mesh_3d] Step 8: Visualising model with electrodes ...\n');

figure('Name', 'EIDORS model — electrodes and refined mesh');
show_fem(fmdl_with_elecs);
title('EIDORS 3-D model with surface electrodes');

if isfield(fmdl_with_elecs, 'electrode') && ~isempty(fmdl_with_elecs.electrode)
    figure('Name', 'Surface electrode patches');
    h_patch = patch('Faces',    fmdl_with_elecs.boundary, ...
                    'Vertices', fmdl_with_elecs.nodes, ...
                    'FaceColor', [0.8 0.8 0.9], ...
                    'EdgeColor', 'none', ...
                    'FaceLighting', 'gouraud');
    hold on;
    color_map = lines(length(fmdl_with_elecs.electrode));

    for k = 1:length(fmdl_with_elecs.electrode)
        elec_faces = fmdl_with_elecs.electrode(k).boundary;
        if ~isempty(elec_faces)
            patch('Faces',      elec_faces, ...
                  'Vertices',   fmdl_with_elecs.nodes, ...
                  'FaceColor',  color_map(k, :), ...
                  'EdgeColor',  'k', ...
                  'FaceAlpha',  0.8);
        else
            elec_nodes = fmdl_with_elecs.electrode(k).nodes;
            plot3(fmdl_with_elecs.nodes(elec_nodes, 1), ...
                  fmdl_with_elecs.nodes(elec_nodes, 2), ...
                  fmdl_with_elecs.nodes(elec_nodes, 3), ...
                  'o', 'MarkerFaceColor', color_map(k, :), ...
                       'MarkerEdgeColor', 'k', 'MarkerSize', 8);
        end
    end
    axis equal;  view(3);  camlight;
    title('Surface electrode patches (refined mesh)');
else
    warning('render_mesh_3d:noElectrodes', 'No electrodes found in final model.');
end

% =========================================================================
%  Step 9 — Clean up temporary Netgen / Gmsh files
% =========================================================================
fprintf('[render_mesh_3d] Step 9: Cleaning up temporary mesh files ...\n');

if ~eidors_debug('query', 'place_elec_on_surf')
    tmp_exts = {'*.stl', '*.vol', '*.mesh', '*.geo'};
    for t = 1:numel(tmp_exts)
        tmp_files = dir(fullfile(tempdir, tmp_exts{t}));
        for k = 1:length(tmp_files)
            delete(fullfile(tmp_files(k).folder, tmp_files(k).name));  % Bug fix: was full()
        end
    end
    if exist('ng.opt', 'file')
        delete('ng.opt');
    end
end
fprintf('[render_mesh_3d] Cleanup complete.\n');
fprintf('[render_mesh_3d] Done.\n');
