%% Bayesian update of spectral acceleration probability distribution parameters (lognormal)
% Assumption: data Y = ln(PSA) follows normal distribution Y ~ N(μ, τ^2), where τ = 1/σ
% Prior: μ|τ ~ N(μ0, 1/(κ0 τ)), τ^2 ~ Gamma(α0, β0)  (i.e., precision τ^2 follows Gamma)
% This is equivalent to the Normal-Inverse-Gamma prior.
% Update procedure: first estimate prior hyperparameters from predicted data, then update with observed data to obtain posterior.
% What is the posterior distribution of acceleration?
% According to your program, there are several levels of "posterior distribution":
% Posterior distribution of model parameters (those controlling the spectral acceleration distribution):
%   Posterior of log-mean μ: follows a t distribution with df=2αn, location=μn, scale=sqrt(βn/(κn*αn))
%   Posterior of log-std σ: σ² follows inverse Gamma with shape αn and scale βn; density of σ itself can be obtained via change-of-variable.
% Posterior predictive distribution of spectral acceleration (new observation):
%   This is likely what you care most about: after observing the predicted and observed data, the distribution of a new PSA*.
%   In log domain: ln(PSA*) | data ~ t_{2αn}( μ_n, sqrt(β_n/α_n * (1+1/κ_n)) ), i.e., a t distribution.
%   In original spectral acceleration domain: PSA* follows a log-t distribution (Lognormal-t), i.e., the exponential of the above t distribution.
%   This is no longer lognormal, but heavy-tailed (due to heavier tails of t), better reflecting the uncertainty in observed data.
% Simple answer: the posterior predictive distribution of spectral acceleration is a log-t distribution;
%   the posterior of μ is a t distribution, and the posterior of σ² is an inverse Gamma distribution.

% If you need to directly use the updated probability model (e.g., generating random spectral accelerations for seismic hazard analysis),
% you can use the point estimates (μ_point, σ_point) given in Section 8 as lognormal parameters, or sample from the posterior predictive distribution (e.g., psa_pred_samples in the code).

clear all; clc; close all;  % Clear workspace, command window, close all figures

%% ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++1. Read seismic data ++++++++++++++++++++++++++++++++++
% ------------------------------------------------------------------------------ Read observed ground-motion data --------------------------------
filePath = 'F:\Measured mainshocks-H-EW.xlsx';   % Path to observed data file
sheetName = 'Mainshocks';           % Sheet name

% ========== Read data (preserve original column names) ==========
opts = detectImportOptions(filePath, 'Sheet', sheetName);  % Auto-detect import options
opts.VariableNamingRule = 'preserve';   % Preserve original column names to avoid modification of special characters
dataEar = readtable(filePath, opts);    % Read observed data table

% ========== Check required columns ==========
requiredCols = {'EventTime','EpicenterLat','EpicenterLon','EpicenterDepth',...
                'Magnitude','RawStationID','StationCode','StationLat','StationLon'};
if ~all(ismember(requiredCols, dataEar.Properties.VariableNames))
    error('Required columns missing in the file. Please check column names.');
end

% ========== Extract spectral acceleration at period 1.2 s ==========
obs_psa = dataEar.('T_1.200');     % Observed values (unit: g, gravitational acceleration)
n_obs = length(obs_psa);           % Number of observed data

% ------------------------------------------------------------------------------ Read earthquake catalog data --------------------------------
% Read station information (first three columns: station code, latitude, longitude)
stationFile = 'F:\Stations.xlsx';
if ~exist(stationFile, 'file')
    error('Station file %s does not exist. Please check the path.', stationFile);
end
stationData = readtable(stationFile);
stationCode = stationData{:, 1};   % Station code (can be string or number)
stationLat  = stationData{:, 2};   % Latitude
stationLon  = stationData{:, 3};   % Longitude
nSta = length(stationCode);
fprintf('Number of stations read: %d\n', nSta);

% Read mainshocks from earthquake catalog (first four columns: event time, latitude, longitude, magnitude)
mainshockFile = 'F:\Earthquake catalog-mainshocks.xlsx';
if ~exist(mainshockFile, 'file')
    error('Mainshock file %s does not exist. Please check the path.', mainshockFile);
end
mainshockData = readtable(mainshockFile);
eventTime = mainshockData{:, 1};   % Event time
eventLat  = mainshockData{:, 2};   % Latitude
eventLon  = mainshockData{:, 3};   % Longitude
eventMag  = mainshockData{:, 4};   % Magnitude
nEvt = length(eventLat);
fprintf('Number of mainshocks read: %d\n', nEvt);

%----------------------------------------------------------------------- Define Haversine distance function (output in km) -------------------------------------------------
haversine_km = @(lat1, lon1, lat2, lon2) ...
    2 * 6371 * asin(sqrt(sind((lat2-lat1)/2).^2 + ...
    cosd(lat1) .* cosd(lat2) .* sind((lon2-lon1)/2).^2));

% Compute distance matrix from each mainshock to each station (nEvt × nSta)
distMatrix = zeros(nEvt, nSta);
fprintf('Computing epicentral distances...\n');
for i = 1:nEvt
    for j = 1:nSta
        distMatrix(i,j) = haversine_km(eventLat(i), eventLon(i), stationLat(j), stationLon(j));
    end
end

%% +++++++++++++++++++++++++++++++++++2. Supplement spectral acceleration data using attenuation model ++++++++++++++++++++++++++++++++++++
% Model: log10(Y) = c1 + c2*M + c3*M^2 + c4 * log10(R + c5 * exp(c6 * M))

C = [1.79, -0.56, 0.11, -0.91, 0.08, 0.44];

for i = 1:nEvt
    for j = 1:nSta
        Attenuation_Sa(i,j) = 10^(C(1,1) + C(1,2)*eventMag(i) + C(1,3)*eventMag(i)^2 + ...
                C(1,4) * log10(distMatrix(i,j) + C(1,5)*exp(C(1,6)*eventMag(i)) + eps));   % +eps to avoid log10(0)
    end
end
Attenuation_Sa_1 = Attenuation_Sa(:);
fprintf('Program execution completed.\n');

%----------------- Filter predicted data: keep events with magnitude >=4 and epicentral distance <=300 km
% Build magnitude matrix (nEvt × nSta)
M_mat = repmat(eventMag, 1, nSta);          % Each column is the same magnitude vector
% Distance matrix distMatrix already computed
% Flatten all matrices to 1D vectors
M_all = M_mat(:);            % All magnitudes
D_all = distMatrix(:);       % All epicentral distances
SA_all = Attenuation_Sa(:);  % All predicted spectral accelerations

% Filter condition: magnitude >= 4 and distance <= 300 km
valid_idx = (M_all >= 4) & (D_all <= 300);
pred_psa = SA_all(valid_idx);
n_pred = length(pred_psa);

fprintf('Number of predicted data points: %d\n', length(pred_psa));
fprintf('Number of observed data points: %d\n', length(obs_psa));

%% +++++++++++++++++++++++++++++++++++++++++++++3. Transform data to logarithmic domain ++++++++++++++++++++++++++++++++++++++++++++++++
% Since we assume ln(PSA) ~ N(μ, σ²), take natural logarithm first
log_pred = log(pred_psa);   % Log of predicted data
log_obs  = log(obs_psa);    % Log of observed data

%% +++++++++++++++++++++++++++++4. Estimate prior hyperparameters from predicted data (empirical Bayes / moment estimation) +++++++++++++++++++++++++++++++++++++
% For Normal-Inverse-Gamma prior, common hyperparameter settings:
%   μ0  : prior mean of log-mean, arbitrary (does not affect much)
%   κ0  : prior sample size (equivalent number of observations, larger means stronger prior)
%   α0, β0 : shape and scale of inverse Gamma (controlling the prior on variance)

% 4.1 Compute sample mean and variance of predicted data
mu_prior_est = mean(log_pred);          % Prior mean of log-mean (location of prior mean)
var_prior_est = var(log_pred);          % Prior estimate of log-variance (prior dispersion)

% 4.2 Set prior strength (κ0 and α0, β0)
% Common practice: take κ0 = 1 (weak prior), α0 = 2, β0 = var_prior_est
% Or set κ0 = n_pred/2 based on predicted sample size, etc. Here we use a moderate prior
%--------------- Weak-information prior hyperparameters ------------------------
% mu_prior_est = 0;
kappa0 = 0.01;   % Prior equivalent sample size, larger means stronger prior (adjustable)
alpha0 = 2;      % Shape parameter, controls concentration of variance prior (larger α0 => more concentrated)
beta0  = 1;      % To make prior expectation of variance equal to var_prior_est, we would set β0 = var_prior_est*(α0-1); here we fix β0=1 for weak prior.

% Output prior hyperparameters
fprintf('\n=== Prior hyperparameters (based on predicted data) ===\n');
fprintf('μ0 = %.4f\n', mu_prior_est);
fprintf('κ0 = %.2f\n', kappa0);
fprintf('α0 = %.2f\n', alpha0);
fprintf('β0 = %.4f\n', beta0);

%% ++++++++++++++++++++++++++++++++++++++++++5. Bayesian update using observed data (conjugate update formulas) ++++++++++++++++++++++++++++++++++++++
% Given observations Y1...Yn ~ N(μ, τ^2)   (τ = 1/σ)
% Posterior hyperparameters:
%   μ_n = (κ0 μ0 + n * ȳ) / (κ0 + n)
%   κ_n = κ0 + n
%   α_n = α0 + n/2
%   β_n = β0 + 1/2 * ( Σ(yi - ȳ)^2 + (κ0 n)/(κ0+n) * (ȳ - μ0)^2 )

n_obs = length(log_obs);        % Number of observed data (recomputed, same as before)
y_bar = mean(log_obs);          % Log-mean of observed data
ss = sum((log_obs - y_bar).^2); % Sum of squared deviations

% Posterior hyperparameters (conjugate update)
mu_post = (kappa0 * mu_prior_est + n_obs * y_bar) / (kappa0 + n_obs);  % Posterior log-mean
kappa_post = kappa0 + n_obs;                                           % Posterior equivalent sample size
alpha_post = alpha0 + n_obs / 2;                                       % Posterior shape parameter
beta_post = beta0 + 0.5 * (ss + (kappa0 * n_obs / (kappa0 + n_obs)) * (y_bar - mu_prior_est)^2);  % Posterior scale parameter

fprintf('\n=== Posterior hyperparameters (updated with observed data) ===\n');
fprintf('μ_n = %.4f\n', mu_post);
fprintf('κ_n = %.2f\n', kappa_post);
fprintf('α_n = %.2f\n', alpha_post);
fprintf('β_n = %.4f\n', beta_post);

%% ++++++++++++++++++++++++++++++++++++++6. Derive posterior distributions of interest (posterior of log-mean μ, posterior predictive distribution) +++++++++++++++++++++++++++++++++++
% ------------------------6.1 Posterior of log-mean μ: t distribution with df = 2α_n (scale parameter sqrt(β_n/(κ_n*α_n))) -----------------------------------
% Its mean is mu_post (location parameter), variance = β_n/(κ_n*(α_n - 1)) (when α_n>1)
% Compute 95% credible interval for μ
t_inv = @(p, dof) tinv(p, dof);   % t distribution quantile function
dof_mu = 2 * alpha_post;           % Degrees of freedom for μ
scale_mu = sqrt(beta_post / (kappa_post * alpha_post));  % Scale parameter for μ
mu_ci_lower = mu_post + t_inv(0.025, dof_mu) * scale_mu; % 2.5% quantile of posterior μ
mu_ci_upper = mu_post + t_inv(0.975, dof_mu) * scale_mu; % 97.5% quantile of posterior μ
fprintf('\n95%% credible interval for posterior log-mean μ: [%.4f, %.4f]\n', mu_ci_lower, mu_ci_upper);

% -----------------------6.2 Posterior predictive distribution: log-domain follows t distribution (df=2α_n, location=μ_post, scale=sqrt(β_n/α_n * (1 + 1/κ_n))) ---------------------
% Transform back to original PSA domain: predictive distribution is log-t
scale_pred = sqrt(beta_post / alpha_post * (1 + 1/kappa_post));
% Generate posterior predictive samples (for plotting)
n_pred_samples = 10000;                                           % Number of samples
t_samples = mu_post + scale_pred * trnd(2*alpha_post, n_pred_samples, 1);  % Sample from t distribution (log domain)
% trnd(2*alpha_post, n_pred_samples, 1) generates n_pred_samples rows, 1 column of random numbers from Student's t with df=2*alpha_post.
% These have mean 0 and variance df/(df-2) (when df>2).
% Multiply by scale_pred and add mu_post to get samples with location mu_post and scale scale_pred.
psa_pred_samples = exp(t_samples);                                % Transform back to original spectral acceleration (unit: g)
Parameters = [dof_mu, mu_post, scale_pred];

%% +++++++++++++++++++++++++++++++++++++++++++++++++++++++++7. Plot: compare prior, posterior, and predictive distributions ++++++++++++++++++++++++++++++++++++++
figure('Position', [100, 100, 1200, 400]);  % Create large figure window (width 1200, height 400 pixels)

% ------------------------------------------------------7.1 Subplot 1: Posterior density of log-mean (t distribution) ---------------------------------------
subplot(1,3,1);
mu_vals = linspace(mu_ci_lower - 0.5, mu_ci_upper + 0.5, 200);  % Range of μ (slightly wider than CI)
pdf_mu = tpdf((mu_vals - mu_post)/scale_mu, dof_mu) / scale_mu; % t distribution PDF
plot(mu_vals, pdf_mu, 'b-', 'LineWidth', 1.5);                   % Plot posterior density
hold on;
xline(mu_prior_est, '--r', 'Prior mean');  % Red dashed line for prior mean
xline(mu_post, '-k', 'Posterior mean');    % Black solid line for posterior mean
xlabel('Log-mean μ'); ylabel('Probability density');
title('Posterior distribution of μ (log-mean)');
legend('Posterior density', 'Prior mean', 'Posterior mean', 'Location','best');
grid on;

% ------------------------------------------------------7.2 Subplot 2: Posterior density of log-standard deviation (σ) ---------------------------------------
subplot(1,3,2);
% Compute 0.1% and 99.9% quantiles of σ² via Gamma distribution
sigma2_low  = gaminv(0.001, alpha_post, 1/beta_post);
sigma2_high = gaminv(0.999, alpha_post, 1/beta_post);
sigma_low  = sqrt(max(sigma2_low, eps));
sigma_high = sqrt(sigma2_high);

sigma2_vals = linspace(sigma2_low, sigma2_high, 300);
% Inverse Gamma density formula (for σ²)
pdf_sigma2 = (beta_post^alpha_post / gamma(alpha_post)) * sigma2_vals.^(-alpha_post-1) .* exp(-beta_post ./ sigma2_vals);
plot(sigma2_vals, pdf_sigma2, 'b-', 'LineWidth', 1.5);
xlabel('σ² (variance)'); ylabel('Probability density');
title('Posterior distribution of σ² (inverse Gamma)');
grid on;

% -------------------------------------------------------7.3 Subplot 3: Posterior predictive distribution (original PSA) ----------------------------------------
subplot(1,3,3);
histogram(psa_pred_samples, 50, 'Normalization', 'pdf', 'FaceAlpha', 0.5); % Posterior predictive samples (density normalized)
hold on;
histogram(obs_psa, 30, 'Normalization', 'pdf', 'FaceAlpha', 0.5);           % Observed data histogram for comparison
xlabel('Spectral acceleration PSA (g)'); ylabel('Probability density');
title('Posterior predictive distribution vs observed data');
legend('Posterior predictive', 'Observed data', 'Location','best');
grid on;

% Save figure (commented out, uncomment if needed)
% saveas(gcf, 'PSA_Bayesian_Update.png');
% fprintf('\nFigure saved as PSA_Bayesian_Update.png\n');

%% +++++++++++++++++++++++++++++++++++++++++++++8. Output statistics of posterior distributions (for later use) +++++++++++++++++++++++++++++++++++++
% ---------------------------------------------------8.1 Mean and median of posterior predictive distribution -----------------------------
pred_mean = mean(psa_pred_samples);
pred_median = median(psa_pred_samples);
pred_std = std(psa_pred_samples);
fprintf('\n=== Posterior predictive distribution statistics (original PSA) ===\n');
fprintf('Mean   = %.4f g\n', pred_mean);
fprintf('Median = %.4f g\n', pred_median);
fprintf('Std    = %.4f g\n', pred_std);

% --------------------------------------------------8.2 95% prediction interval of posterior predictive ---------------------------------
pred_ci = prctile(psa_pred_samples, [2.5, 97.5]);
fprintf('95%% prediction interval: [%.4f, %.4f] g\n', pred_ci(1), pred_ci(2));

%% +++++++++++++++++++++++++++9. Optional: compute point estimates of updated parameters (for probabilistic model) ++++++++++++++++++++++++++++++
% Point estimates of posterior parameters (expectations)
mu_point = mu_post;                       % Point estimate of log-mean (posterior mean)
sigma2_point = beta_post / (alpha_post - 1); % Posterior expectation of variance (requires α_post>1)
sigma_point = sqrt(sigma2_point);
fprintf('\n=== Point estimates of updated lognormal distribution parameters ===\n');
fprintf('μ (log-mean) = %.4f\n', mu_point);
fprintf('σ (log-std)  = %.4f\n', sigma_point);