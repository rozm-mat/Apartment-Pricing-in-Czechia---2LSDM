"""
Two-Level SDM — single entry point for running and saving model results.

Defaults to the benchmark specification (hex resolution 6, exponential kernel,
k=12, bandwidth=500).  Pass command-line arguments to override.

Usage
-----
    python run_model.py                          # benchmark (res=6)
    python run_model.py --res 5 --k 16           # best res-5 model
    python run_model.py --res 6 --out Results/MyRun --prefix myrun

Outputs saved to <out>/
    <prefix>_summary.csv   — one-row model summary
    <prefix>_se.csv        — SEs and t-stats for all parameters
    <prefix>_impacts.csv   — direct / indirect / total effects
    <prefix>_alpha.csv     — posterior hex-level random effects

Theta covariates
----------------
THETA_COLS controls which observation-level covariates receive a spatial lag
(W1 * X_bar * theta term).  Only continuous variables with genuine spillover
justification are included; binary dummies for disposition, ownership, energy
class etc. are property-specific and excluded.
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

import argparse
import os
import numpy as np
import pandas as pd
from two_level_sdm import (run,
                            build_knn_weights,
                            build_exponential_weights,
                            build_gaussian_weights,
                            build_hybrid_weights,
                            build_inverse_distance_weights)

# ── Spatial-lag covariate selection ───────────────────────────────────────────
# Continuous variables whose spatial lag has a theoretical spillover
# interpretation in a hedonic housing model.
THETA_COLS = [
    'size_m2',               # apartment size composition of neighbors
    'floors_total',          # total floors in building
    'closest_bus_stop',      # public-transport access
    'closest_train_stop',
    'closest_pub',
    'closest_restaurant',
    'closest_cafe',
    'closest_fast_food',
    'closest_bar',
    'closest_school',
    'closest_university',
    'closest_kindergarten',
    'closest_pharmacy',
    'closest_hospital',
    'crime_in_1km',          # neighborhood safety (already area-level)
    'betweenness_normalized', # street-network centrality
]

# ── Argument parsing ───────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description='Run two-level SDM and save results.')
parser.add_argument('--res',          type=int,   default=6,
                    help='H3 hex resolution (default: 6)')
parser.add_argument('--k',            type=int,   default=12,
                    help='KNN neighbours for W1 (default: 12)')
parser.add_argument('--w1',           type=str,   default='exponential',
                    choices=['exponential', 'gaussian', 'knn', 'inv_dist', 'hybrid'],
                    help='W1 weight matrix type (default: exponential)')
parser.add_argument('--bandwidth',    type=float, default=500.0,
                    help='Kernel bandwidth in metres for exponential/gaussian (default: 500)')
parser.add_argument('--alpha',        type=float, default=1.0,
                    help='Distance decay exponent for inv_dist/hybrid (default: 1.0)')
parser.add_argument('--binary-weight',type=float, default=0.5, dest='binary_weight',
                    help='Binary share lambda for hybrid kernel (default: 0.5)')
parser.add_argument('--out',          type=str,   default='Results/Models',
                    help='Output directory (default: Results/Models)')
parser.add_argument('--prefix',       type=str,   default='best',
                    help='File-name prefix for outputs (default: best)')
args = parser.parse_args()

HEX_PATHS = {5: 'Data/hex_5.gpkg', 6: 'Data/hex_6.gpkg', 7: 'Data/hex_7.gpkg'}
if args.res not in HEX_PATHS:
    sys.exit(f'ERROR: --res must be one of {list(HEX_PATHS)}')

# ── Resolve W1 builder and kwargs ─────────────────────────────────────────────
W1_BUILDERS = {
    'exponential': (build_exponential_weights,
                    {'k': args.k, 'bandwidth': args.bandwidth}),
    'gaussian':    (build_gaussian_weights,
                    {'k': args.k, 'bandwidth': args.bandwidth}),
    'knn':         (build_knn_weights,
                    {'k': args.k}),
    'inv_dist':    (build_inverse_distance_weights,
                    {'k': args.k, 'alpha': args.alpha}),
    'hybrid':      (build_hybrid_weights,
                    {'k': args.k, 'alpha_decay': args.alpha,
                     'binary_weight': args.binary_weight}),
}
w1_builder, w1_kwargs = W1_BUILDERS[args.w1]

os.makedirs(args.out, exist_ok=True)

# ── Run model ─────────────────────────────────────────────────────────────────
out = run(
    data_path='Data/data_fit.gpkg',
    hex_path=HEX_PATHS[args.res],
    hex_resolution=args.res,
    k_obs=args.k,
    standardize=True,
    verbose=True,
    w1_builder=w1_builder,
    w1_kwargs=w1_kwargs,
    w1_name=args.w1,
    compute_extras=True,
    theta_cols=THETA_COLS,
)

p       = out['params']
se_df   = out['se_df']
impacts = out['impacts']

# ── Helpers ───────────────────────────────────────────────────────────────────
def save_csv(df, path):
    try:
        df.to_csv(path, index=False, encoding='utf-8')
        print(f"  Saved: {path}  ({len(df)} rows)")
    except PermissionError:
        print(f"  WARNING: {path} is locked (close in Excel) — skipping.")

def fp(name):
    return os.path.join(args.out, f'{args.prefix}_{name}.csv')

# ── 1. SE table ───────────────────────────────────────────────────────────────
if se_df is not None:
    save_csv(se_df, fp('se'))

# ── 2. Impacts table ─────────────────────────────────────────────────────────
if impacts is not None:
    feat_names = out['feat_names']
    rows = []
    for name in feat_names:
        rows.append({
            'variable':    name,
            'direct':      impacts['direct'].get(name, np.nan),
            'indirect':    impacts['indirect'].get(name, np.nan),
            'total':       impacts['total'].get(name, np.nan),
            'se_direct':   impacts['se_direct'].get(name, np.nan),
            'se_indirect': impacts['se_indirect'].get(name, np.nan),
            'se_total':    impacts['se_total'].get(name, np.nan),
        })
    imp_df = pd.DataFrame(rows)
    imp_df['t_direct']   = imp_df['direct']   / imp_df['se_direct'].replace(0, np.nan)
    imp_df['t_indirect'] = imp_df['indirect']  / imp_df['se_indirect'].replace(0, np.nan)
    imp_df['t_total']    = imp_df['total']     / imp_df['se_total'].replace(0, np.nan)
    save_csv(imp_df, fp('impacts'))

# ── 3. Summary row ────────────────────────────────────────────────────────────
icc = p['sigma2_u'] / (p['sigma2_u'] + p['sigma2_e'])
summary = {
    'hex_resolution': p['hex_resolution'],
    'w1_spec':        args.w1,
    'w1_k':           args.k,
    'w1_bandwidth':   args.bandwidth if args.w1 in ('exponential', 'gaussian') else None,
    'w1_alpha':       args.alpha     if args.w1 in ('inv_dist', 'hybrid')      else None,
    'w1_bin_weight':  args.binary_weight if args.w1 == 'hybrid'                else None,
    'n':              p['n'],
    'm_active':       p['m'],
    'k':              p['k'],
    'k_bar':          len(out['theta_feat_names']),
    'p':              p['p'],
    'rho1':           round(p['rho1'],        6),
    'rho2':           round(p['rho2'],        6),
    'sigma2_e':       round(p['sigma2_e'],    6),
    'sigma2_u':       round(p['sigma2_u'],    6),
    'ICC':            round(icc,              6),
    'neg_logL':       round(p['neg_log_lik'], 4),
    'AIC':            round(p['aic'],         4),
    'BIC':            round(p['bic'],         4),
    'converged':      p['converged'],
    'theta_cols':     '|'.join(out['theta_feat_names']),
    'y_mean':         round(p['y_mean'],      6),
    'y_std':          round(p['y_std'],       6),
}
save_csv(pd.DataFrame([summary]), fp('summary'))

# ── 4. Posterior hex effects ──────────────────────────────────────────────────
alpha_hat = out['alpha_hat']
if alpha_hat is not None:
    active_idx = out['active_hex_idx']
    hex_df     = out['hex_df']
    alpha_df   = (hex_df.iloc[active_idx][['h3_address', 'lon', 'lat']]
                  .copy().reset_index(drop=True))
    alpha_df['alpha_hat'] = alpha_hat
    save_csv(alpha_df, fp('alpha'))

print("\n  Done.")
