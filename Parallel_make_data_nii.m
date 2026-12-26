% =========================================================================
% FILE 1: SCRIPT TẠO DỮ LIỆU SONG SONG (make_data_parallel.m)
% Phiên bản tự động xử lý tất cả các file và slice, với quy ước đặt tên mới
% =========================================================================
%clear; clc; close all;

%% --- THAM SỐ CẤU HÌNH ---
DATA_DIR             = 'Covid';                        % Thư mục chứa các file .mat nguồn
output_dir           = 'eidors_gnn_datasets_1010_32_ca_heo_valid';   % Thư mục gốc để lưu kết quả
n_el                 = 32;                                % Số lượng điện cực
TIMEOUT_SECONDS      = 250;                               % Thời gian chờ tối đa (10 phút) cho mỗi slice
SCAN_COUNTER_START   = 1;                                 % Số bắt đầu cho quy ước đặt tên file

% Tự động xóa và tạo lại thư mục đầu ra
if exist(output_dir, 'dir')
    fprintf('Phát hiện thư mục dữ liệu cũ, đang xóa: %s\n', output_dir);
    rmdir(output_dir, 's');
end
RAW_DIR = fullfile(output_dir, 'raw');
mkdir(RAW_DIR);

%% --- KHỞI TẠO EIDORS VÀ PARALLEL POOL (ĐÃ SỬA LỖI) ---

EIDORS_PATH = 'path/to/eidors-v3.12-ng/eidors';
EIDORS_STARTUP_FILE = fullfile(EIDORS_PATH, 'startup.m');
% Thêm đường dẫn vào client chính (phiên làm việc hiện tại)

if ~isdeployed && isempty(strfind(path, EIDORS_PATH))
    addpath(genpath(EIDORS_PATH));
    run(EIDORS_STARTUP_FILE);
end

% Mở một parallel pool nếu chưa có
p = gcp('nocreate');
if isempty(p)
    p = parpool;
end

%% PHẦN SỬA LỖI QUAN TRỌNG
% Chạy EIDORS startup script trên TẤT CẢ các workers
fprintf('Dang khoi tao EIDORS tren tat ca cac workers...\n');
% --- THAY THẾ BẰNG ĐOẠN CODE NÀY ---
spmd
    evalin('base', ['run(''' EIDORS_STARTUP_FILE ''')']);
end
fprintf('Khoi tao EIDORS tren workers hoan tat.\n');

%% --- BƯỚC 1: TẢI DỮ LIỆU HÌNH HỌC ---
fprintf('BƯỚC 1: Đang tìm kiếm các file .mat nguồn...\n');
addpath("Covid"); % Thêm đường dẫn chứa file .mat
mats = dir(fullfile(DATA_DIR, '*.mat'));
if isempty(mats)
    error('Không tìm thấy file .mat nào trong thư mục: %s', DATA_DIR);
end
fprintf('✔️ Tìm thấy %d file .mat để xử lý.\n', numel(mats));

%% --- VÒNG LẶP CHÍNH QUA TẤT CẢ CÁC FILE SCAN ---
scan_counter = SCAN_COUNTER_START; % Khởi tạo biến đếm file
for fidx = 1:numel(mats) % Lặp qua tất cả các file .mat đã tìm thấy
    matfile = fullfile(mats(fidx).folder, mats(fidx).name);
    fprintf('\n🚀 Bắt đầu xử lý file %d/%d: %s\n', fidx, numel(mats), mats(fidx).name);
    S = load(matfile);
    
    % Trích xuất dữ liệu biên dạng
    A_thorax = S.all_thorax_boundaries;
    A_rlung = S.all_rlung_boundaries;
    A_llung = S.all_llung_boundaries;
    A_infections = S.all_infection_boundaries;

    if isempty(A_thorax)
        fprintf('⚠️ File %s không có dữ liệu thorax. Bỏ qua.\n', mats(fidx).name);
        continue;
    end
    
    % Tự động xác định tất cả các lát cắt hợp lệ (có dữ liệu thorax)
    num_slices_total = numel(A_thorax);
    valid_slice_indices = find(~cellfun(@isempty, A_thorax));8 
    if isempty(valid_slice_indices)
        fprintf('⚠️ File %s không có lát cắt hợp lệ nào. Bỏ qua.\n', mats(fidx).name);
        continue;
    end
    fprintf('   -> File này có %d lát cắt hợp lệ.\n', numel(valid_slice_indices));

    % "Cắt lát" dữ liệu trước để tối ưu hóa
    thorax_subset = A_thorax(valid_slice_indices);
    rlung_subset = A_rlung(valid_slice_indices);
    llung_subset = A_llung(valid_slice_indices);
    infections_subset = A_infections(valid_slice_indices);
    
    % --- Giai đoạn 1: Gửi tác vụ song song ---
    num_tasks = numel(valid_slice_indices);
    F(num_tasks) = parallel.FevalFuture;

    fprintf('   📤 Đang gửi %d tác vụ đến workers...\n', num_tasks);
    for ii = 1:num_tasks
        geometry = struct();
        geometry.thorax = thorax_subset{ii};
        geometry.rlung = rlung_subset{ii};
        geometry.llung = llung_subset{ii};
        geometry.infections = infections_subset{ii};

        F(ii) = parfeval(p, @process_slice_function_lung, 3, geometry, n_el);
    end

    % --- Giai đoạn 2: Thu thập kết quả ---
    fprintf('   📥 Đang lấy kết quả từ workers (timeout = %d giây)...\n', TIMEOUT_SECONDS);
    results_dataset = cell(1, num_tasks);
    results_mesh = cell(1, num_tasks);
    
    for ii = 1:num_tasks
        slice_idx = valid_slice_indices(ii);
        completed_in_time = wait(F(ii), 'finished', TIMEOUT_SECONDS);
        
        if completed_in_time
            try
                %[dataset, mesh_info, worker_id] = fetchOutputs(F(ii));
                [dataset, mesh_info, worker_id] = fetchOutputs(F(ii));
                % kiểm tra số phép đo
                fprintf('   -> Slice %d có %d phép đo.\n', slice_idx, length(dataset.voltage_diff));
                results_dataset{ii} = dataset;
                results_mesh{ii} = mesh_info;
                fprintf('   ✔️ Slice %d: Hoàn thành (Worker %d).\n', slice_idx, worker_id);
            catch ME
                fprintf('   ❌ Slice %d: Worker báo lỗi: %s\n', slice_idx, ME.message);
            end
        else
            fprintf('   ⌛ Slice %d: TIMEOUT! Tác vụ bị hủy.\n', slice_idx);
            cancel(F(ii));
        end
    end
    
    % --- Giai đoạn 3: Lưu kết quả ---
    fprintf('   💾 Đang lưu kết quả cho file hiện tại...\n');
    for ii = 1:num_tasks
        if ~isempty(results_dataset{ii}) && ~isempty(results_mesh{ii})
            slice_idx = valid_slice_indices(ii);
            
            mesh_to_save = results_mesh{ii};
            dataset_to_save = results_dataset{ii};
            
            % Cập nhật tên file theo quy ước mới
            mesh_savename = sprintf('mesh_%d_info_%04d.mat', scan_counter, slice_idx);
            dataset_savename = sprintf('gnn_dataset_%d_%04d.mat', scan_counter, slice_idx);
            
            save(fullfile(RAW_DIR, mesh_savename), '-struct', 'mesh_to_save', '-v7.3');
            save(fullfile(RAW_DIR, dataset_savename), '-struct', 'dataset_to_save', '-v7.3');
        end
    end
    
    fprintf('--- Xử lý xong file %s ---\n', mats(fidx).name);
    scan_counter = scan_counter + 1; % Tăng biến đếm cho file .mat tiếp theo
end

fprintf('\n🎉 TOÀN BỘ QUÁ TRÌNH HOÀN TẤT. Dữ liệu đã được lưu tại: %s\n', RAW_DIR);

