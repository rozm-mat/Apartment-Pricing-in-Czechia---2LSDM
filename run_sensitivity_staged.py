"""
Staged sensitivity analysis for the two-level SDM.

Stage 1 — Full scan
    5 W1 types × 3 W2 resolutions (5/6/7) = 15 models.
    All at default parameters (k=16, type defaults), W2 ring=1, no decay.
    For each W1 type the best resolution (lowest AIC) advances to Stage 2.

Stage 2 — Parameter optimisation
    For each of the 5 best (W1 type, resolution) pairs, grid-search over k
    and the type-specific parameter:
      knn_binary  : k
      inv_dist    : k × alpha
      exponential : k × bandwidth (h)
      gaussian    : k × bandwidth (h)
      hybrid      : k × binary_weight (lambda)
    Best spec (lowest AIC across all Stage-2 models) is re-run with
    compute_extras=True for the full SE table and impacts.
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

import os
import itertools
import numpy as np
import pandas as pd
from two_level_sdm import (
    run,
    build_knn_weights,
    build_inverse_distance_weights,
    build_exponential_weights,
    build_gaussian_weights,
    build_hybrid_weights,
)

THETA_COLS = [
    'size_m2',
    'floors_total',
    'closest_bus_stop',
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
    'crime_in_1km',
    'betweenness_normalized',
]

os.makedirs('Results/Sensitivity', exist_ok=True)

DATA_PATH = 'Data/data_fit.gpkg'
HEX_PATHS = {
    5: 'Data/hex_5.gpkg',
    6: 'Data/hex_6.gpkg',
    7: 'Data/hex_7.gpkg',
}

# ── Stage-1 catalogue: (display_name, builder, default_kwargs) ───────────────
# inv_dist entered twice to cover alpha=1 and alpha=2 as representative defaults
W1_STAGE1 = [
    ('knn_binary',  build_knn_weights,             {'k': 16}),
    ('inv_dist', build_inverse_distance_weights, {'k': 16, 'alpha': 1.0}),
    ('exponential', build_exponential_weights,      {'k': 16}),
    ('gaussian',    build_gaussian_weights,         {'k': 16}),
    ('hybrid',      build_hybrid_weights,           {'k': 16, 'binary_weight': 0.5}),
]

# ── Stage-2 parameter grids (per W1 type) ────────────────────────────────────
# Each entry: list of kwarg-dicts to pass to the builder (k always included)
K_GRID = [8, 12, 16, 24, 32]

def _make_grid(w1_name):
    if w1_name == 'knn_binary':
        return [{'k': k} for k in K_GRID]
    if w1_name == 'inv_dist':
        return [{'k': k, 'alpha': a}
                for k, a in itertools.product(K_GRID, [0.5, 1.0, 1.5, 2.0, 2.5, 3.0])]
    if w1_name == 'exponential':
        return [{'k': k, 'bandwidth': bw}
                for k, bw in itertools.product(K_GRID, [None, 500, 1000, 2000, 3000])]
    if w1_name == 'gaussian':
        return [{'k': k, 'bandwidth': bw}
                for k, bw in itertools.product(K_GRID, [None, 500, 1000, 2000, 3000])]
    if w1_name == 'hybrid':
        return [{'k': k, 'binary_weight': lam}
                for k, lam in itertools.product(K_GRID, [0.1, 0.25, 0.5, 0.75, 0.9])]
    raise ValueError(f'Unknown W1 type: {w1_name}')


# ── Helpers ───────────────────────────────────────────────────────────────────
W1_BUILDER = {name: (builder, default_kw)
              for name, builder, default_kw in W1_STAGE1}


def _run_model(w1_name, w1_kwargs, res, compute_extras=False, verbose=False):
    builder, _ = W1_BUILDER[w1_name]
    return run(
        data_path=DATA_PATH,
        hex_path=HEX_PATHS[res],
        hex_resolution=res,
        w1_builder=builder,
        w1_kwargs=w1_kwargs,
        w1_name=w1_name,
        compute_extras=compute_extras,
        verbose=verbose,
        theta_cols=THETA_COLS,
    )


def _summary_row(out, w1_name, w1_kwargs, res):
    p   = out['params']
    icc = p['sigma2_u'] / (p['sigma2_u'] + p['sigma2_e'])
    row = {
        'w1_spec':  w1_name,
        'hex_res':  res,
        'n':        p['n'],
        'm_active': p['m'],
        'rho1':     round(p['rho1'],       4),
        'rho2':     round(p['rho2'],       4),
        'sigma2_e': round(p['sigma2_e'],   5),
        'sigma2_u': round(p['sigma2_u'],   5),
        'ICC':      round(icc,             4),
        'neg_logL': round(p['neg_log_lik'], 2),
        'AIC':      round(p['aic'],         2),
        'BIC':      round(p['bic'],         2),
        'converged': p['converged'],
    }
    row.update(w1_kwargs)   # flatten k, alpha, bandwidth, binary_weight into columns
    return row


def _save_csv(df, path):
    try:
        df.to_csv(path, index=False, encoding='utf-8')
        print(f'  Saved: {path}  ({len(df)} rows)')
    except PermissionError:
        print(f'  WARNING: {path} is locked — skipping.')


def _kwarg_str(kw):
    return '  '.join(f'{k}={v}' for k, v in kw.items())


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 1 — Full scan
# ══════════════════════════════════════════════════════════════════════════════
n_s1 = len(W1_STAGE1) * len(HEX_PATHS)
print('\n' + '#' * 65)
print(f'  STAGE 1 — Full scan  ({n_s1} models)')
print('#' * 65)

stage1_rows = []
counter = 0
for w1_name, _, default_kw in W1_STAGE1:
    for res in sorted(HEX_PATHS):
        counter += 1
        print(f'\n[S1 {counter:2d}/{n_s1}]  W1={w1_name}  {_kwarg_str(default_kw)}  res={res}')
        try:
            out = _run_model(w1_name, default_kw, res,
                             compute_extras=False, verbose=False)
            row = _summary_row(out, w1_name, default_kw, res)
        except Exception as e:
            print(f'  ERROR: {e}')
            row = {'w1_spec': w1_name, 'hex_res': res,
                   'AIC': np.inf, 'converged': False, **default_kw}
        stage1_rows.append(row)
        print(f'  -> AIC={row.get("AIC", "n/a")}  '
              f'rho1={row.get("rho1", "n/a")}  rho2={row.get("rho2", "n/a")}')

stage1_df = pd.DataFrame(stage1_rows).sort_values('AIC').reset_index(drop=True)
_save_csv(stage1_df, 'Results/Sensitivity/sensitivity_stage1_scan.csv')

print('\n  Stage 1 results (sorted by AIC):')
cols1 = ['w1_spec', 'hex_res', 'k', 'rho1', 'rho2', 'ICC', 'AIC', 'converged']
print(stage1_df[[c for c in cols1 if c in stage1_df.columns]].to_string(index=False))

# Best resolution per W1 type (lowest AIC among converged runs)
top_per_type = (stage1_df[stage1_df['converged'] == True]
                .sort_values('AIC')
                .groupby('w1_spec', sort=False)
                .first()
                .reset_index()[['w1_spec', 'hex_res']]
                .to_dict('records'))
print(f'\n  Best resolution per W1 type advancing to Stage 2:')
for i, t in enumerate(top_per_type, 1):
    print(f'    {i}. W1={t["w1_spec"]}  res={t["hex_res"]}')


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2 — Parameter optimisation for top-3 pairs
# ══════════════════════════════════════════════════════════════════════════════
stage2_specs = []
for pair in top_per_type:
    for kw in _make_grid(pair['w1_spec']):
        stage2_specs.append((pair['w1_spec'], pair['hex_res'], kw))

n_s2 = len(stage2_specs)
print('\n' + '#' * 65)
print(f'  STAGE 2 — Parameter optimisation  ({n_s2} models)')
print('#' * 65)

stage2_rows = []
for counter, (w1_name, res, kw) in enumerate(stage2_specs, 1):
    print(f'\n[S2 {counter:3d}/{n_s2}]  W1={w1_name}  {_kwarg_str(kw)}  res={res}')
    try:
        out = _run_model(w1_name, kw, res, compute_extras=False, verbose=False)
        row = _summary_row(out, w1_name, kw, res)
    except Exception as e:
        print(f'  ERROR: {e}')
        row = {'w1_spec': w1_name, 'hex_res': res,
               'AIC': np.inf, 'converged': False, **kw}
    stage2_rows.append(row)
    print(f'  -> AIC={row.get("AIC", "n/a")}  '
          f'rho1={row.get("rho1", "n/a")}  rho2={row.get("rho2", "n/a")}')

stage2_df = pd.DataFrame(stage2_rows).sort_values('AIC').reset_index(drop=True)
_save_csv(stage2_df, 'Results/Sensitivity/sensitivity_stage2_params.csv')

print('\n  Stage 2 — top-15 by AIC:')
cols2 = ['w1_spec', 'hex_res', 'k', 'alpha', 'bandwidth', 'binary_weight',
         'rho1', 'rho2', 'ICC', 'AIC', 'converged']
print(stage2_df[[c for c in cols2 if c in stage2_df.columns]]
      .head(15).to_string(index=False))


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 3 — Full estimation of best spec
# ══════════════════════════════════════════════════════════════════════════════
best      = stage2_df[stage2_df['converged'] == True].iloc[0]
best_name = best['w1_spec']
best_res  = int(best['hex_res'])

# Reconstruct best kwargs from the row (drop non-kwarg columns)
_non_kw = {'w1_spec', 'hex_res', 'n', 'm_active', 'rho1', 'rho2',
           'sigma2_e', 'sigma2_u', 'ICC', 'neg_logL', 'AIC', 'BIC', 'converged'}
best_kw = {col: best[col]
           for col in stage2_df.columns
           if col not in _non_kw and not pd.isna(best.get(col, np.nan))}
# bandwidth=None was stored as NaN; restore it if the type uses bandwidth
if best_name in ('exponential', 'gaussian') and 'bandwidth' not in best_kw:
    best_kw['bandwidth'] = None

print('\n' + '#' * 65)
print(f'  STAGE 3 — Full estimation of best spec')
print(f'    W1={best_name}  {_kwarg_str(best_kw)}  res={best_res}')
print('#' * 65)

out_best = _run_model(best_name, best_kw, best_res,
                      compute_extras=True, verbose=True)

# SE table
if out_best['se_df'] is not None:
    _save_csv(out_best['se_df'], 'Results/Sensitivity/sensitivity_best_se.csv')

# Impacts table
if out_best['impacts'] is not None:
    feat_names = out_best['feat_names']
    imp = out_best['impacts']
    imp_rows = []
    for fname in feat_names:
        imp_rows.append({
            'variable':    fname,
            'direct':      imp['direct'].get(fname, np.nan),
            'indirect':    imp['indirect'].get(fname, np.nan),
            'total':       imp['total'].get(fname, np.nan),
            'se_direct':   imp['se_direct'].get(fname, np.nan),
            'se_indirect': imp['se_indirect'].get(fname, np.nan),
            'se_total':    imp['se_total'].get(fname, np.nan),
        })
    imp_df = pd.DataFrame(imp_rows)
    imp_df['t_direct']   = imp_df['direct']   / imp_df['se_direct'].replace(0, np.nan)
    imp_df['t_indirect'] = imp_df['indirect']  / imp_df['se_indirect'].replace(0, np.nan)
    imp_df['t_total']    = imp_df['total']     / imp_df['se_total'].replace(0, np.nan)
    _save_csv(imp_df, 'Results/Sensitivity/sensitivity_best_impacts.csv')

# Summary
_save_csv(pd.DataFrame([_summary_row(out_best, best_name, best_kw, best_res)]),
          'Results/Sensitivity/sensitivity_best_summary.csv')

# Alpha
if out_best['alpha_hat'] is not None:
    active_idx = out_best['active_hex_idx']
    hex_df     = out_best['hex_df']
    alpha_df   = (hex_df.iloc[active_idx][['h3_address', 'lon', 'lat']]
                  .copy().reset_index(drop=True))
    alpha_df['alpha_hat'] = out_best['alpha_hat']
    _save_csv(alpha_df, 'Results/Sensitivity/sensitivity_best_alpha.csv')

# Combined
_save_csv(pd.concat([stage1_df.assign(stage='scan'),
                     stage2_df.assign(stage='param_opt')],
                    ignore_index=True),
          'Results/Sensitivity/sensitivity_all.csv')

print('\n' + '=' * 65)
print('  Files saved:')
print('    Results/Sensitivity/sensitivity_stage1_scan.csv')
print('    Results/Sensitivity/sensitivity_stage2_params.csv')
print('    Results/Sensitivity/sensitivity_best_se.csv')
print('    Results/Sensitivity/sensitivity_best_impacts.csv')
print('    Results/Sensitivity/sensitivity_best_summary.csv')
print('    Results/Sensitivity/sensitivity_best_alpha.csv')
print('    Results/Sensitivity/sensitivity_all.csv')
print('=' * 65)
