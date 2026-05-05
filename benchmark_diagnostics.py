"""
Benchmark diagnostics:
  1. Run the model (or load existing results)
  2. ICC per covariate across hex cells
  3. Correlation between X and W1X (multicollinearity check)
  4. Direct / indirect / total effects table
"""

import sys, os
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, '.')
from two_level_sdm import (
    run, load_observations, load_hex_grid,
    build_X, build_knn_weights, build_hex_weights,
    build_assignment, _row_std,
)

os.makedirs('Results', exist_ok=True)

# ── 1. Run benchmark model ────────────────────────────────────────────
out = run(
    data_path='Data/data_fit.gpkg',
    hex_path='Data/hex_6.gpkg',
    hex_resolution=6,
    k_obs=16,
    standardize=True,
    verbose=False,
    compute_extras=True,
)

p_res      = out['params']
impacts    = out['impacts']
feat_names = out['feat_names']
rho1       = p_res['rho1']
beta_vec   = np.array([p_res['beta'][f]        for f in feat_names])
theta_vec  = np.array([p_res['theta']['W*'+f]  for f in feat_names])

print(f"\n  rho1 = {rho1:.4f}   rho2 = {p_res['rho2']:.4f}")

# ── 2. Rebuild matrices (needed for ICC and W1X correlation) ──────────
df     = load_observations('Data/data_fit.gpkg')
hex_df = load_hex_grid('Data/hex_6.gpkg', resolution=6)
X, _   = build_X(df, standardize=True)

W1 = build_knn_weights(df['x_m'].values, df['y_m'].values, k=16)
W2 = build_hex_weights(hex_df, ring_size=1)
Gamma, hex_ids = build_assignment(
    df['lon'].values, df['lat'].values, hex_df, resolution=6)

outside = (hex_ids == -1)
if outside.any():
    keep = ~outside
    X, W1, Gamma, hex_ids = X[keep], W1[keep][:, keep], Gamma[keep], hex_ids[keep]

active  = np.unique(hex_ids[hex_ids >= 0])
G_act   = Gamma[:, active]
n, k    = X.shape
m       = len(active)

# ── 3. ICC per covariate ──────────────────────────────────────────────
# ICC = between-hex variance / total variance
# Between-hex variance: variance of hex means (weighted by hex size)
hex_means = np.zeros((m, k))
hex_counts = np.zeros(m)
for hi, h in enumerate(active):
    mask = (hex_ids == h)
    hex_means[hi] = X[mask].mean(axis=0)
    hex_counts[hi] = mask.sum()

grand_mean   = X.mean(axis=0)
between_var  = np.average((hex_means - grand_mean)**2, weights=hex_counts, axis=0)
total_var    = X.var(axis=0)
within_var   = total_var - between_var
icc          = between_var / total_var

print(f"\n{'='*65}")
print(f"  ICC and W1X correlation per covariate")
print(f"{'='*65}")

# ── 4. Corr(X, W1X) per covariate ────────────────────────────────────
W1X = np.array(W1 @ X)
corr_x_w1x = np.array([
    float(np.corrcoef(X[:, j], W1X[:, j])[0, 1]) for j in range(k)
])

# ── 5. Effects ────────────────────────────────────────────────────────
W1_eigs = np.linalg.eigvals(W1.toarray()).real
denom   = 1.0 - rho1 * W1_eigs

direct_vec   = np.array([
    float(np.mean((beta_vec[j] + theta_vec[j] * W1_eigs) / denom))
    for j in range(k)
])
total_vec    = (beta_vec + theta_vec) / (1.0 - rho1)
indirect_vec = total_vec - direct_vec

# ── 6. Print summary table ────────────────────────────────────────────
print(f"\n  {'Feature':<28} {'ICC':>6} {'corr(X,W1X)':>12} "
      f"{'beta':>8} {'theta':>8} {'direct':>8} {'indirect':>9} {'total':>8}")
print(f"  {'-'*95}")
for j, f in enumerate(feat_names):
    print(f"  {f:<28} {icc[j]:>6.3f} {corr_x_w1x[j]:>12.3f} "
          f"{beta_vec[j]:>8.4f} {theta_vec[j]:>8.4f} "
          f"{direct_vec[j]:>8.4f} {indirect_vec[j]:>9.4f} {total_vec[j]:>8.4f}")

# ── 7. Save diagnostics CSV ───────────────────────────────────────────
diag_df = pd.DataFrame({
    'feature':      feat_names,
    'ICC':          icc.round(4),
    'corr_X_W1X':  corr_x_w1x.round(4),
    'beta':         beta_vec.round(4),
    'theta':        theta_vec.round(4),
    'direct':       direct_vec.round(4),
    'indirect':     indirect_vec.round(4),
    'total':        total_vec.round(4),
})
diag_df.to_csv('Results/benchmark_diagnostics.csv', index=False)
print(f"\n  Saved -> Results/benchmark_diagnostics.csv")
print(f"\n  Model ICC (sigma2_u / (sigma2_u + sigma2_e)) = "
      f"{p_res['sigma2_u'] / (p_res['sigma2_u'] + p_res['sigma2_e']):.4f}")
