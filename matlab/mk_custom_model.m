function inv_mdl = mk_custom_model(shape, n_elec, max_element_size)
% MK_CUSTOM_MODEL  Build a complete EIDORS inverse model from a custom 2-D shape.
%
% Supports both simple convex/concave boundaries and complex domains with
% labelled sub-regions (e.g., thorax + bilateral lungs + infection foci).
%
% Syntax
%   inv_mdl = mk_custom_model(shape, n_elec, max_element_size)
%
% Inputs
%   shape            - Domain geometry. Two forms are accepted:
%                      (a) [N x 2] numeric array of boundary vertices (simple
%                          domain, no sub-regions).
%                      (b) Cell array encoding sub-regions compatible with
%                          ng_mk_2d_model, e.g.:
%                          {thorax_boundary, {lung_left, 2}, {lung_right, 3}}
%                          where each sub-region cell is {vertices, material_id}.
%   n_elec           - Number of electrodes to place on the boundary.
%   max_element_size - Maximum FEM element size (controls mesh resolution).
%                      For complex shapes, this value may be overridden by
%                      sizes specified inside the cell array.
%
% Output
%   inv_mdl  - Complete EIDORS inv_model struct with:
%                .fwd_model   — forward model with stimulation patterns
%                .solve       — default EIDORS solver
%                .hyperparameter.value
%                .RtR_prior
%                .reconst_type = 'difference'
%
% Examples
%   % Simple circular domain
%   theta = linspace(0, 2*pi, 64)';
%   circle = [cos(theta), sin(theta)];
%   imdl = mk_custom_model(circle, 16, 0.08);
%
%   % Anatomically conformal thoracic domain with bilateral lungs
%   thorax = flipud(shape_library('get','adult_male','boundary'));
%   rlung  = shape_library('get','adult_male','right_lung');
%   llung  = shape_library('get','adult_male','left_lung');
%   imdl   = mk_custom_model({thorax, {llung, 2}, {rlung, 3}}, 16, 0.05);
%   show_fem(imdl.fwd_model);
%
% Dependencies
%   EIDORS v3.10+ (https://eidors3d.sourceforge.net/)
%
% See also: ng_mk_2d_model, mk_stim_patterns, valid_inv_model

if nargin < 3
    error('mk_custom_model:badInput', ...
        'Three arguments required: shape, n_elec, max_element_size.');
end

% -------------------------------------------------------------------------
% Step 1 — Build the base forward model
% -------------------------------------------------------------------------
fprintf('[mk_custom_model] Step 1: Building forward model ...\n');

if isnumeric(shape)
    % Simple domain: pass as {vertices, max_h} pair
    fprintf('  -> Simple (single-region) domain detected.\n');
    fmdl_base = ng_mk_2d_model({shape, max_element_size}, n_elec);
elseif iscell(shape)
    % Complex domain: sub-region sizes are embedded in the cell array
    fprintf('  -> Complex (multi-region) domain detected.\n');
    fmdl_base = ng_mk_2d_model(shape, n_elec);
else
    error('mk_custom_model:badInput', ...
        '"shape" must be a numeric [N x 2] matrix or a cell array.');
end

if isempty(fmdl_base.elems)
    error('mk_custom_model:meshFailed', ...
        'Mesh generation failed. Check that boundary vertices are valid and ordered correctly.');
end

% -------------------------------------------------------------------------
% Step 2 — Attach stimulation patterns and complete the forward model
% -------------------------------------------------------------------------
fprintf('[mk_custom_model] Step 2: Attaching stimulation patterns ...\n');

options   = {'no_meas_current', 'no_rotate_meas'};
n_rings   = 1;
[stim_patterns, meas_select] = mk_stim_patterns( ...
    n_elec, n_rings, '{ad}', '{ad}', options, 1);

fmdl_base.stimulation        = stim_patterns;
fmdl_base.meas_select        = meas_select;
fmdl_base.solve              = 'eidors_default';
fmdl_base.system_mat         = 'eidors_default';
fmdl_base.jacobian           = 'eidors_default';
fmdl_base.normalize_measurements = 0;

fwd_mdl = eidors_obj('fwd_model', fmdl_base);

% -------------------------------------------------------------------------
% Step 3 — Construct the inverse model
% -------------------------------------------------------------------------
inv_mdl.name                    = 'EIT-GT custom model v2.0';
inv_mdl.solve                   = 'eidors_default';
inv_mdl.hyperparameter.value    = 0.01;
inv_mdl.RtR_prior               = 'eidors_default';
inv_mdl.jacobian_bkgnd.value    = 1;
inv_mdl.reconst_type            = 'difference';
inv_mdl.fwd_model               = fwd_mdl;

inv_mdl = eidors_obj('inv_model', inv_mdl);
valid_inv_model(inv_mdl);

fprintf('[mk_custom_model] Model built successfully (%d nodes, %d elements, %d electrodes).\n', ...
    size(fwd_mdl.nodes, 1), size(fwd_mdl.elems, 1), n_elec);

end
