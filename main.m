%% ============================================================
%% PLKG Scheme for Vehicular IoT - CSI Cell Array Implementation
%% Based on: "A Bidirectional Cooperative Adaptive Quantization-Based 
%%            Physical Layer Key Generation Scheme for Vehicular IoT"
%% ============================================================

clear all; close all; clc;

%% ========== 1. PARAMETER CONFIGURATION (FROM TABLES 1 & 2) ==========
fprintf('Initializing parameters...\n');

% System-level parameters (Table 1)
fc = 28e9;                  % Carrier frequency (Hz)
B = 2e9;                    % Bandwidth (Hz)
Pt_dBm = 0;                 % Transmit power (dBm)
Pt = 10^(Pt_dBm/10)*1e-3;   % Convert to Watts
probe_interval = 3.6e-6;    % Probe signal interval (s)
coherence_time = 35.8e-6;   % Coherence time (s)
veh_speed = 45/3.6;         % Vehicle speed (m/s, midpoint of 30-60 km/h)
comm_dist = 100;            % Communication distance (m)
noise_power_dBm = -81;      % Noise power (dBm)
noise_power = 10^(noise_power_dBm/10)*1e-3; % Convert to Watts

% DPF-RS parameters (Table 2)
L_win = 16;                 % Sliding window length for mean calculation
T_update = 50;              % Eigen-decomposition update interval
kappa = 0.02;               % Gaussian perturbation coefficient
beta = 0.33;                % Smoothing factor
gamma_w = 1.07;             % Weight exponent
epsilon = 1e-6;             % Regularization term

% ACQG-BC parameters (Table 2)
Ns = 1536000;               % Number of random source samples (not used directly)
gamma_delta = 0.5;          % Decision threshold coefficient
gamma_S = 0.5;              % Safety margin coefficient
mu_adj = 0.1;               % Guard band narrowing step
mu_inc = 0.2;               % Guard band widening step
delta_min = 1e-3;           % Minimum guard band width
delta_max = 0.2;            % Maximum guard band width
L_sigma = 100;              % Sliding window for statistics
guard_band_ratio = 0.3;     % Initial guard band ratio
q_bits = 2;                 % Quantization bits (Q = 2^q)
Q_levels = 2^q_bits;        % Number of quantization intervals (4)

% Simulation settings
SNR_dB = 20;                % Signal-to-Noise Ratio (dB) (kept for reference)
rng(42);                    % Set random seed for reproducibility

%% ========== 2. LOAD AND PROCESS CSI DATA ==========
fprintf('Loading CSI dataset...\n');

% Load CSI data 
load RSF1_Car4_high_fencha_CSI.mat
CSI = CIR_RSU1_Car4;

% Verify CSI is a cell array
if ~iscell(CSI)
    error('CSI data is not a cell array!');
end

% Get dimensions
[num_rows, num_samples] = size(CSI); % Should be 1×1500
fprintf('CSI cell array size: %d rows × %d columns\n', num_rows, num_samples);

% Each cell should be 128×32
if num_rows == 1
    sample_cell = CSI{1,1};
    [num_subcarriers, num_antennas] = size(sample_cell);
    fprintf('Each cell size: %d subcarriers × %d antennas\n', num_subcarriers, num_antennas);
else
    error('Unexpected CSI dimensions! Expected 1×N cell array.');
end

% Initialize arrays for amplitude and phase
alpha = zeros(num_samples, num_subcarriers); % Amplitude: samples × subcarriers
phi   = zeros(num_samples, num_subcarriers); % Phase: samples × subcarriers

% Extract amplitude and phase from CSI cells
for i = 1:num_samples
    if ~isempty(CSI{1,i})
        % Get CSI for this sample: 128×32
        csi_data = CSI{1,i};
        
        % Handle NaN and Inf values
        csi_data(isnan(csi_data)) = 0;
        csi_data(isinf(csi_data)) = 0;
        
        % Average across antennas (32 antennas -> 128×1)
        csi_avg = mean(csi_data, 2); % 128×1
        
        % Extract amplitude and phase, store as row vectors (1×128)
        alpha(i, :) = abs(csi_avg)';
        phi(i, :)   = angle(csi_avg)';
    else
        warning('CSI cell %d is empty, skipping...', i);
        alpha(i, :) = zeros(1, num_subcarriers);
        phi(i, :)   = zeros(1, num_subcarriers);
    end
end

% Store CIR structure (compatible with original code)
CIR.amplitude = alpha;
CIR.phase = phi;
CIR.delays = (0:num_subcarriers-1)' * 1e-9; % Synthetic delays
CIR.num_paths = num_subcarriers;
CIR.time = (0:num_samples-1)' * probe_interval;

% Update N_paths for DPF-RS
N_paths = num_subcarriers; % 128

fprintf('CSI processing completed. Using %d paths (subcarriers).\n', N_paths);

%% ========== 3. DPF-RS: DECORRELATION-PERTURBATION FUSION RANDOM SOURCE ==========
fprintf('Constructing DPF-RS random source...\n');

% Preallocate
A_vec    = zeros(num_samples, N_paths); % each row: 1×128
A_demean = zeros(num_samples, N_paths);
A_decorr = zeros(num_samples, N_paths);
Z_complex = zeros(num_samples, N_paths);
weights  = zeros(num_samples, N_paths);
zeta     = zeros(num_samples, 1);
S        = zeros(num_samples, 1);

% Initialize sliding window for mean
mean_window = zeros(L_win, N_paths);

% Initialize weights (exponential moving average)
prev_weights = ones(1, N_paths) / N_paths;

% Eigen-decomposition variables
V_prev = [];               % Will be N_paths × N_paths
eigen_update_counter = 0;

for t_idx = 1:num_samples
    %% 3.1 Feature extraction and preprocessing
    % (2) Construct amplitude vector (already a row)
    A_vec(t_idx, :) = alpha(t_idx, :);   % [FIXED] removed transpose
    
    % (3) Sliding window mean calculation
    if t_idx <= L_win
        mean_window(t_idx, :) = A_vec(t_idx, :);
    else
        mean_window = [mean_window(2:end, :); A_vec(t_idx, :)];
    end
    mean_vec = mean(mean_window, 1); % 1×128
    
    % (4) Demeaning
    A_demean(t_idx, :) = A_vec(t_idx, :) - mean_vec;
    
    %% 3.2 Decorrelation processing based on K-L transform
    eigen_update_counter = eigen_update_counter + 1;
    
    if isempty(V_prev) || mod(eigen_update_counter, T_update) == 0
        % Covariance matrix estimation and regularization
        start_idx = max(1, t_idx - L_win + 1);
        C_hat = cov(A_demean(start_idx:t_idx, :), 'omitrows'); % 128×128
        
        % Check if covariance matrix is valid
        if any(isnan(C_hat(:))) || any(isinf(C_hat(:)))
            C_hat = eye(N_paths);
        end
        
        C_reg = C_hat + epsilon * eye(N_paths);
        
        % Eigen-decomposition
        [V, D] = eig(C_reg);
        [~, idx] = sort(diag(D), 'descend');
        V_prev = V(:, idx); % 128×128, keep all eigenvectors
    end
    
    % Orthogonal transformation (A_demean(t_idx,:) is 1×128, V_prev is 128×128)
    A_decorr(t_idx, :) = A_demean(t_idx, :) * V_prev; % [FIXED] removed transpose
    
    %% 3.3 Weighted fusion and perturbation injection
    % (1) Complex reassembly
    Z_complex(t_idx, :) = A_decorr(t_idx, :) .* exp(1j * phi(t_idx, :));
    
    % (2) Adaptive weighted fusion
    current_amplitudes = alpha(t_idx, :); % 1×128
    for n = 1:N_paths
        prev_weights(n) = (1 - beta) * prev_weights(n) + beta * (current_amplitudes(n))^gamma_w;
    end
    weights(t_idx, :) = prev_weights / sum(prev_weights);
    
    % Weighted fusion signal (1×128 * 1×128' -> scalar) [FIXED] removed transpose on Z
    zeta(t_idx) = sum(weights(t_idx, :) .* Z_complex(t_idx, :));
    
    % (3) Gaussian perturbation injection
    if t_idx >= L_win
        mov_avg_amp = mean(abs(zeta(t_idx-L_win+1 : t_idx)));
    else
        mov_avg_amp = mean(abs(zeta(1:t_idx)));
    end
    
    sigma_p_sq = kappa * (mov_avg_amp)^2;
    X = sqrt(sigma_p_sq/2) * randn();
    Y = sqrt(sigma_p_sq/2) * randn();
    n_p = complex(X, Y);
    
    % (4) Final random source
    S(t_idx) = zeta(t_idx) + n_p;
end

% Store DPF-RS output
DPF_RS.signal = S;
DPF_RS.zeta = zeta;
DPF_RS.weights = weights;

%% ========== 4. ACQG-BC: ADAPTIVE QUANTIZATION WITH GUARD BAND ==========
fprintf('Running ACQG-BC quantization...\n');

% Split into Alice and Bob (simulate non-ideal channel reciprocity)
S_Alice = real(S) + 0.01 * randn(size(S));
S_Bob   = real(S) + 0.01 * randn(size(S));

% Preallocate
GIB_Alice   = zeros(num_samples, 1);
GIB_Bob     = zeros(num_samples, 1);
d_norm_Alice = zeros(num_samples, 1);
d_norm_Bob   = zeros(num_samples, 1);
quant_bits_Alice = nan(num_samples, q_bits);
quant_bits_Bob   = nan(num_samples, q_bits);

% [FIXED] guard_band_width now has Q_levels elements (one per quantization interval)
guard_band_width = guard_band_ratio * ones(Q_levels, 1); 
guard_band_history = zeros(num_samples, Q_levels); % Track all intervals

% Initialize statistics buffers (for Alice's d_norm values in each interval)
stats_buffer = cell(Q_levels, 1);
for i = 1:Q_levels
    stats_buffer{i} = []; % Start with empty vector
end

% (1) Initial threshold configuration using KDE
[pdf_Alice, xi_Alice] = ksdensity(S_Alice, 'Bandwidth', 1.06*std(S_Alice)*length(S_Alice)^(-1/5));
[pdf_Bob, xi_Bob]     = ksdensity(S_Bob,   'Bandwidth', 1.06*std(S_Bob)*length(S_Bob)^(-1/5));

cdf_Alice = cumsum(pdf_Alice) * (xi_Alice(2) - xi_Alice(1));
cdf_Bob   = cumsum(pdf_Bob)   * (xi_Bob(2)   - xi_Bob(1));

% Find quantile thresholds (Q_levels + 1 boundaries)
thresholds_Alice = zeros(Q_levels + 1, 1);
thresholds_Bob   = zeros(Q_levels + 1, 1);
for i = 0:Q_levels
    target_cdf = i / Q_levels;
    [~, idx] = min(abs(cdf_Alice - target_cdf));
    thresholds_Alice(i+1) = xi_Alice(idx);
    [~, idx] = min(abs(cdf_Bob - target_cdf));
    thresholds_Bob(i+1) = xi_Bob(idx);
end

% Optional: Symmetrize thresholds around median (kept as original, may be removed if not needed)
% median_val = median([thresholds_Alice; thresholds_Bob]);
% thresholds_Alice = median_val + (thresholds_Alice - median(thresholds_Alice));
% thresholds_Bob   = median_val + (thresholds_Bob   - median(thresholds_Bob));

% Grey coding map for 2 bits
grey_map = [0 0; 0 1; 1 1; 1 0]; % 00, 01, 11, 10

% Main quantization loop
for t_idx = 1:num_samples
    T_A = thresholds_Alice;
    T_B = thresholds_Bob;
    
    % Determine interval for Alice
    interval_A = find(S_Alice(t_idx) >= T_A(1:end-1) & S_Alice(t_idx) < T_A(2:end), 1);
    if isempty(interval_A)
        interval_A = Q_levels; % Edge case
    end
    
    % Determine interval for Bob
    interval_B = find(S_Bob(t_idx) >= T_B(1:end-1) & S_Bob(t_idx) < T_B(2:end), 1);
    if isempty(interval_B)
        interval_B = Q_levels;
    end
    
    % [FIXED] Get guard band width for the specific interval (index now safe up to Q_levels)
    delta_i_A = guard_band_width(interval_A);
    delta_i_B = guard_band_width(interval_B); % Bob uses his own interval's width (symmetric assumption)
    
    %% ========== Alice's GIB and d_norm ==========
    T_L_A = T_A(interval_A) + delta_i_A * (T_A(interval_A+1) - T_A(interval_A));
    T_U_A = T_A(interval_A+1) - delta_i_A * (T_A(interval_A+1) - T_A(interval_A));
    D_scale_A = (T_U_A - T_L_A) / 2;
    
    if S_Alice(t_idx) >= T_L_A && S_Alice(t_idx) <= T_U_A
        GIB_Alice(t_idx) = 0; % Inside quantization region
        d_raw = min(abs(S_Alice(t_idx) - T_L_A), abs(S_Alice(t_idx) - T_U_A));
        d_norm_Alice(t_idx) = d_raw / D_scale_A;
    else
        GIB_Alice(t_idx) = 1; % In guard band
        if S_Alice(t_idx) < T_L_A
            d_raw = abs(S_Alice(t_idx) - T_A(interval_A));
        else
            d_raw = abs(S_Alice(t_idx) - T_A(interval_A+1));
        end
        d_norm_Alice(t_idx) = -d_raw / D_scale_A;
    end
    
    %% ========== Bob's GIB and d_norm ==========
    T_L_B = T_B(interval_B) + delta_i_B * (T_B(interval_B+1) - T_B(interval_B));
    T_U_B = T_B(interval_B+1) - delta_i_B * (T_B(interval_B+1) - T_B(interval_B));
    D_scale_B = (T_U_B - T_L_B) / 2;
    
    if S_Bob(t_idx) >= T_L_B && S_Bob(t_idx) <= T_U_B
        GIB_Bob(t_idx) = 0;
        d_raw = min(abs(S_Bob(t_idx) - T_L_B), abs(S_Bob(t_idx) - T_U_B));
        d_norm_Bob(t_idx) = d_raw / D_scale_B;
    else
        GIB_Bob(t_idx) = 1;
        if S_Bob(t_idx) < T_L_B
            d_raw = abs(S_Bob(t_idx) - T_B(interval_B));
        else
            d_raw = abs(S_Bob(t_idx) - T_B(interval_B+1));
        end
        d_norm_Bob(t_idx) = -d_raw / D_scale_B;
    end
    
    % Store Alice's d_norm into the corresponding interval's buffer
    stats_buffer{interval_A} = [stats_buffer{interval_A}, d_norm_Alice(t_idx)];
    if length(stats_buffer{interval_A}) > L_sigma
        stats_buffer{interval_A}(1) = []; % Remove oldest
    end
    
    % (4) Adaptive guard band update (every 10 samples, for current interval only)
    % [FIXED] Only update the interval actually observed (interval_A)
    if mod(t_idx, 10) == 0 && t_idx > L_sigma
        i = interval_A; % Current interval for Alice (Bob's interval could differ, but we assume symmetric update)
        if ~isempty(stats_buffer{i})
            sigma_tilde = median(stats_buffer{i});
            std_hat     = std(stats_buffer{i});
            
            delta_threshold = gamma_delta * sigma_tilde;
            S_i = sigma_tilde + gamma_S * std_hat;
            
            % Calculate the current difference between Alice and Bob d_norm
            D_i = abs(d_norm_Alice(t_idx) - d_norm_Bob(t_idx));
            
            if D_i < delta_threshold
                % Decrease guard band (expand quantization region)
                guard_band_width(i) = max(delta_min, guard_band_width(i) - mu_adj * (S_i - D_i));
            else
                % Increase guard band (shrink quantization region)
                guard_band_width(i) = min(delta_max, guard_band_width(i) + mu_inc * (D_i - S_i));
            end
        end
    end
    
    % Record guard band history for plotting (all intervals)
    guard_band_history(t_idx, :) = guard_band_width;
    
    %% (6) Quantization decision (Grey coding)
    if GIB_Alice(t_idx) == 0 && GIB_Bob(t_idx) == 0
        % Both samples lie in quantization region
        quant_bits_Alice(t_idx, :) = grey_map(interval_A, :);
        quant_bits_Bob(t_idx, :)   = grey_map(interval_B, :);
    end
end

% Store ACQG-BC results
ACQG_BC.Alice_bits = quant_bits_Alice;
ACQG_BC.Bob_bits   = quant_bits_Bob;
ACQG_BC.GIB_Alice  = GIB_Alice;
ACQG_BC.GIB_Bob    = GIB_Bob;
ACQG_BC.d_norm_Alice = d_norm_Alice;
ACQG_BC.d_norm_Bob   = d_norm_Bob;
ACQG_BC.guard_band_history = guard_band_history;

%% ========== 5. PERFORMANCE METRICS CALCULATION ==========
fprintf('Calculating performance metrics...\n');

% Remove discarded samples (where bits are NaN)
valid_idx = ~isnan(quant_bits_Alice(:,1)) & ~isnan(quant_bits_Bob(:,1));
bits_A = quant_bits_Alice(valid_idx, :);
bits_B = quant_bits_Bob(valid_idx, :);

% Key Disagreement Rate (KDR)
total_bits = numel(bits_A);
disagreements = sum(bits_A(:) ~= bits_B(:));
KDR = disagreements / total_bits;

% Key Generation Efficiency (KGE)
KGE = sum(valid_idx) / num_samples;

% Normalized Entropy
all_bits = [bits_A(:); bits_B(:)];
[unique_vals, ~, ic] = unique(all_bits);
probabilities = accumarray(ic, 1) / length(all_bits);
entropy = -sum(probabilities .* log2(probabilities + eps));
max_entropy = log2(length(unique_vals));
normalized_entropy = entropy / max_entropy;

fprintf('\n========== PERFORMANCE RESULTS ==========\n');
fprintf('Key Disagreement Rate (KDR): %.6f\n', KDR);
fprintf('Key Generation Efficiency (KGE): %.6f\n', KGE);
fprintf('Normalized Entropy: %.6f\n', normalized_entropy);
fprintf('Total valid samples: %d / %d\n', sum(valid_idx), num_samples);
fprintf('==========================================\n');
fprintf('✅ Simulation completed successfully with CSI data!\n');