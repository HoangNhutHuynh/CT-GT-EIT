function view3d(S, name)
% 3D view of one stacked result, with base MATLAB only (showvol needs the Image Processing Toolbox).
%   S = load('results16/volumes_scan4.mat');
%   view3d(S, 'eitgt')        % truth, onestep, unet, resnet or eitgt; drag to rotate
%   view3d(S)                 % all five side by side, rotating together
names  = {'truth','onestep','unet','resnet','eitgt'};
titles = {'Truth','One-step image','Graph U-Net','Graph-ResNet','EIT-GT (proposed)'};
if nargin > 1
    k = strcmp(names, name);
    assert(any(k), 'name must be one of: %s', strjoin(names, ', '));
    names = names(k); titles = titles(k);
end
figure('Color', 'w');
ax = gobjects(1, numel(names));
for i = 1:numel(names)
    ax(i) = subplot(1, numel(names), i); hold on
    surf3(S.(['lung_' names{i}]), [0.24 0.44 0.71], 0.25);
    surf3(S.(['inc_'  names{i}]), [0.85 0.45 0.10], 1);
    daspect([1 1 2]); axis tight off; view(0, 8);   % front view; one in-plane voxel = 2 CT pixels
    camlight headlight; lighting gouraud; material dull
    h = title(titles{i});
    set(h, 'Visible', 'on');
    if strcmp(names{i}, 'eitgt'), set(h, 'Color', [0.75 0 0]); end
end
setappdata(gcf, 'link', linkprop(ax, {'CameraPosition','CameraUpVector','CameraTarget'}));
rotate3d on
end

function surf3(V, color, alpha)
V  = double(V);
fv = isosurface(V, 0.5);
if isempty(fv.vertices), return, end                 % the graph networks show no inclusion
p = patch(fv, 'FaceColor', color, 'EdgeColor', 'none', 'FaceAlpha', alpha);
isonormals(V, p);
end
