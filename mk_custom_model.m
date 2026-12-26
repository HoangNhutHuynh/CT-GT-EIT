function inv_mdl = mk_custom_model(shape, n_elec, max_element_size)
% MK_CUSTOM_MODEL: Tao mot mo hinh nguoc (inv_model) hoan chinh tu mot hinh dang tuy chinh.
% PHIEN BAN 2.0: Ho tro ca hinh dang don gian va hinh dang phuc tap co vung con.
%
% Cach su dung:
%   inv_mdl = mk_custom_model(shape, n_elec, max_element_size)
%
% Dau vao:
%   shape   - Co the la mot trong hai dang:
%             1. Ma tran Nx2 cac dinh cua duong bao (cho hinh don gian).
%             2. Cell array dinh nghia hinh hoc voi cac vung con,
%                vi du: {thorax, {lung1, 2}, {lung2, 3}}
%   n_elec           - So luong dien cuc.
%   max_element_size - Kich thuoc phan tu luoi toi da (kiem soat do min).
%                      DOI VOI HINH DANG PHUC TAP, KICH THUOC NAY CO THE
%                      DUOC GHI DE BOI KICH THUOC TRONG CELL ARRAY.
%
% Dau ra:
%   inv_mdl          - Mot cau truc mo hinh nguoc (inv_model) hoan chinh.
%
% Vi du 1 (Hinh don gian):
%   simple_shape = [0,0; 1,0; 1,1; 0,1];
%   imdl = mk_custom_model(simple_shape, 16, 0.08);
%
% Vi du 2 (Hinh phuc tap):
%   thorax = flipud(shape_library('get','adult_male','boundary'));
%   rlung  = shape_library('get','adult_male','right_lung');
%   llung  = shape_library('get','adult_male','left_lung');
%   complex_shape = {thorax, {llung, 2}, {rlung, 3}};
%   imdl = mk_custom_model(complex_shape, 16, 0.05);
%   show_fem(imdl.fwd_model);

% Kiem tra cac dau vao
if nargin < 3
    error('Can cung cap du 3 tham so: shape, n_elec, max_element_size');
end

%% Buoc 1: Tao fwd_model co ban tu hinh dang tuy chinh
fprintf('Buoc 1: Dang tao fwd_model co ban...\n');

% Kiem tra loai dau vao 'shape' va xu ly tuong ung
if isnumeric(shape)
    % Truong hop 1: Hinh dang don gian (ma tran dinh)
    fprintf('   -> Phat hien hinh dang don gian. Tao luoi...\n');
    shape_for_ng = {shape, max_element_size};
    fmdl_base = ng_mk_2d_model(shape_for_ng, n_elec);
elseif iscell(shape)
    % Truong hop 2: Hinh dang phuc tap co vung con (cell array)
    fprintf('   -> Phat hien hinh dang phuc tap. Tao luoi voi cac vung con...\n');
    fmdl_base = ng_mk_2d_model(shape, n_elec);
else
    error('Dinh dang cua tham so "shape" khong hop le. Phai la ma tran so hoac cell array.');
end

if isempty(fmdl_base.elems)
    error('Khong the tao luoi tu hinh dang da cho. Kiem tra lai du lieu dau vao.');
end

%% Buoc 2: "Lam giau" fwd_model va xay dung inv_model xung quanh no
fprintf('Buoc 2: Dang hoan thien fwd_model va xay dung inv_model...\n');

% Them cac mau kich thich va lua chon phep do
options = {'no_meas_current','no_rotate_meas'};
n_rings = 1;
[stim_patterns, meas_select] = mk_stim_patterns(n_elec, n_rings, '{ad}', '{ad}', options, 1);
fmdl_base.stimulation = stim_patterns;
fmdl_base.meas_select = meas_select;

% Them cac truong solver va cache vao fwd_model
fmdl_base.solve = 'eidors_default';
fmdl_base.system_mat = 'eidors_default';
fmdl_base.jacobian = 'eidors_default';
fmdl_base.normalize_measurements = 0;

% Hoan thien fwd_model object
fwd_mdl = eidors_obj('fwd_model', fmdl_base);

% Bay gio, xay dung cau truc inv_model xung quanh fwd_model da hoan thien
inv_mdl.solve = 'eidors_default';
inv_mdl.hyperparameter.value = 0.01;
inv_mdl.RtR_prior = 'eidors_default';
inv_mdl.jacobian_bkgnd.value = 1;
inv_mdl.reconst_type = 'difference';
inv_mdl.fwd_model = fwd_mdl;

% Dat ten mo ta cho mo hinh
inv_mdl.name = 'EIDORS custom_model v2.0';

% Hoan thien inv_model object
inv_mdl = eidors_obj('inv_model', inv_mdl);

% Kiem tra tinh hop le cua mo hinh vua tao
valid_inv_model(inv_mdl);
fprintf('Da tao thanh cong mo hinh nguoc tuy chinh.\n');

end