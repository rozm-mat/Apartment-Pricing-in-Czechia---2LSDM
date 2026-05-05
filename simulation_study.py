"""
Monte Carlo simulation study — Two-Level SDM parameter stability
=================================================================

Generates synthetic data from the model DGP, estimates the SDM on each
replicate, and summarises bias, RMSE, and coverage across iterations.

DGP
---
Level 1:  y  = rho1 * W1 * y  +  beta * x  +  theta * W1*x  +  Gamma * alpha + eps
Level 2:  alpha = rho2 * W2 * alpha  +  gamma * z  +  u

    eps ~ N(0, sig2e * I_n)
    u   ~ N(0, sig2u * I_m)

Spatial structure
-----------------
- m hexagons arranged on a regular grid (default: 3 × 4 = 12)
- n_per_hex observations per hex, scattered uniformly within each cell
- W1 = KNN k=4, row-standardised (most links within-hex, some cross-hex)
- W2 = queen contiguity of hex grid (H3-style ring-1 adjacency)
- Gamma = assignment matrix (1 if observation i belongs to hex h)

Usage
-----
    python simulation_study.py                         # defaults
    python simulation_study.py --n_iter 500 --rho1 0.3 --rho2 0.4
    python simulation_study.py --n_iter 200 --fix_rho  # fix rho at true values
    python simulation_study.py --plot                  # save plots after run

Parameters (all via argparse, see bottom)
------------------------------------------
    --n_iter      int     number of Monte Carlo replications (default: 1000)
    --n_per_hex   int     observations per hex cell (default: 10 → n ≈ 1000)
    --n_hex_rows  int     hex grid rows (default: 10)
    --n_hex_cols  int     hex grid columns (default: 10)
    --rho1        float   true level-1 SAR parameter (default: 0.18)
    --rho2        float   true level-2 SAR parameter (default: 0.36)
    --beta        float   true direct effect of x (default: 0.5)
    --theta       float   true spatial lag effect of x (default: 0.2)
    --gamma       float   true hex-level effect of z (default: 0.4)
    --sig2e       float   true obs-level variance (default: 0.3)
    --sig2u       float   true hex-level variance (default: 0.3)
    --k_w1        int     KNN k for W1 (default: 4)
    --fix_rho     flag    if set, fix rho1/rho2 at true values during estimation
    --seed        int     base random seed (default: 0)
    --out_csv     str     path for results CSV (default: simulation_results.csv)
    --plot        flag    if set, generate summary plots after run
"""

import argparse
import sys
import warnings
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import KDTree
from scipy.sparse.linalg import spsolve

warnings.filterwarnings('ignore')

# Import estimator from the SDM pipeline
sys.path.insert(0, '.')
try:
    from two_level_sdm import (
        neg_mll_and_grad, _make_S, _row_std, estimate
    )
except ImportError:
    raise ImportError(
        "two_level_sdm.py must be in the same directory.\n"
        "Run from the project root: python simulation_study.py"
    )


# ══════════════════════════════════════════════════════════════════
# 1.  SPATIAL STRUCTURE GENERATORS
# ══════════════════════════════════════════════════════════════════

def make_hex_grid(n_rows, n_cols, cell_size=1.0):
    """
    Generate centroid coordinates for a regular offset hex grid.

    Hexagons are arranged in a brick-offset pattern:
    odd columns are shifted up by cell_size / 2.

    Returns
    -------
    centroids : (m, 2) array   (x, y) centroid of each hex cell
    """
    centroids = []
    dx = cell_size
    dy = cell_size * np.sqrt(3) / 2   # vertical spacing for hex grid

    for row in range(n_rows):
        for col in range(n_cols):
            x = col * dx + (0.5 * dx if row % 2 == 1 else 0.0)
            y = row * dy
            centroids.append([x, y])

    return np.array(centroids)


def scatter_observations(centroids, n_per_hex, cell_size=1.0, rng=None):
    """
    Place n_per_hex observations uniformly within each hex cell.

    Uses a circular approximation (radius = cell_size / 2) for simplicity.

    Returns
    -------
    coords   : (n, 2) array   observation coordinates
    hex_ids  : (n,)   int     hex index for each observation
    """
    if rng is None:
        rng = np.random.default_rng(0)

    m      = len(centroids)
    coords = []
    hex_ids = []

    r = cell_size * 0.48   # slightly less than full radius to avoid overlap

    for h, centre in enumerate(centroids):
        # Uniform scatter within a disc
        angles = rng.uniform(0, 2 * np.pi, n_per_hex)
        radii  = r * np.sqrt(rng.uniform(0, 1, n_per_hex))
        xs     = centre[0] + radii * np.cos(angles)
        ys     = centre[1] + radii * np.sin(angles)
        for x, y in zip(xs, ys):
            coords.append([x, y])
            hex_ids.append(h)

    return np.array(coords), np.array(hex_ids)


def build_w1(coords, k=4):
    """
    KNN weight matrix for observations (row-standardised).
    k=4 gives mostly within-hex links with cross-hex links at boundaries.
    """
    n = len(coords)
    dists, idxs = KDTree(coords).query(coords, k=k + 1)
    rows = np.repeat(np.arange(n), k)
    cols = idxs[:, 1:].ravel()
    W    = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return _row_std(W)


def build_w2(centroids, cell_size=1.0):
    """
    Queen contiguity weight matrix for hex cells (row-standardised).
    Two cells are neighbours if their centroid distance <= 1.1 * cell_size
    (catches the 6 ring-1 neighbours of each hexagon).
    """
    m     = len(centroids)
    tree  = KDTree(centroids)
    pairs = tree.query_pairs(r=cell_size * 1.1)
    rows, cols = zip(*[(i, j) for i, j in pairs] +
                       [(j, i) for i, j in pairs]) if pairs else ([], [])
    W = sparse.csr_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(m, m)
    ) if rows else sparse.csr_matrix((m, m))
    return _row_std(W)


def build_gamma(hex_ids, m):
    """
    Observation-to-hex assignment matrix Gamma (n × m).
    """
    n    = len(hex_ids)
    rows = np.arange(n)
    W    = sparse.csr_matrix(
        (np.ones(n), (rows, hex_ids)), shape=(n, m)
    )
    return W


# ══════════════════════════════════════════════════════════════════
# 2.  DATA GENERATING PROCESS
# ══════════════════════════════════════════════════════════════════

def generate_data(true_params, W1, W2, Gamma, rng):
    """
    Draw one realisation from the two-level SDM DGP.

    Model:
        Level 2:  alpha = (I - rho2*W2)^{-1} (gamma*z + u)
        Level 1:  y     = (I - rho1*W1)^{-1} (beta*x + theta*W1*x + Gamma*alpha + eps)

    Parameters
    ----------
    true_params : dict   keys: rho1, rho2, beta, theta, gamma, sig2e, sig2u
    W1, W2      : sparse weight matrices
    Gamma       : (n x m) assignment matrix
    rng         : numpy Generator

    Returns
    -------
    y, X, Z     : arrays ready for estimate()
    """
    rho1  = true_params['rho1']
    rho2  = true_params['rho2']
    beta  = true_params['beta']
    theta = true_params['theta']
    gamma = true_params['gamma']
    sig2e = true_params['sig2e']
    sig2u = true_params['sig2u']

    n = W1.shape[0]
    m = W2.shape[0]

    # Covariates — standardised so coefficients are comparable
    x = rng.standard_normal(n)
    z = rng.standard_normal(m)
    X = x.reshape(-1, 1)
    Z = z.reshape(-1, 1)

    # Level-2: alpha = S2^{-1} (gamma*z + u)
    S2    = _make_S(rho2, W2).tocsc()
    u     = rng.normal(0, np.sqrt(sig2u), m)
    alpha = spsolve(S2, gamma * z + u)

    # Level-1: y = S1^{-1} (beta*x + theta*W1*x + Gamma*alpha + eps)
    S1    = _make_S(rho1, W1).tocsc()
    eps   = rng.normal(0, np.sqrt(sig2e), n)
    W1x   = np.array(W1 @ x).flatten()
    rhs   = beta * x + theta * W1x + Gamma @ alpha + eps
    y     = spsolve(S1, rhs)

    return y, X, Z


# ══════════════════════════════════════════════════════════════════
# 3.  SINGLE REPLICATE
# ══════════════════════════════════════════════════════════════════

def _impacts(rho1, beta, theta, W1_eigs):
    """
    Compute direct, indirect, and total effects for the level-1 SDM covariate x.

    Uses the eigenvalue-based exact formula (LeSage & Pace 2009):
      S(x) = (I - rho1*W1)^{-1} (beta*I + theta*W1)
      Direct   = (1/n) * tr(S(x))      = mean of (beta + theta*lambda) / (1 - rho1*lambda)
      Total    = (beta + theta) / (1 - rho1)   [exact for row-standardised W]
      Indirect = Total - Direct
    """
    denom    = 1.0 - rho1 * W1_eigs
    direct   = float(np.mean((beta + theta * W1_eigs) / denom))
    total    = (beta + theta) / (1.0 - rho1)
    indirect = total - direct
    return direct, indirect, total


def run_one(true_params, W1, W2, Gamma, rng, W1_eigs, fix_rho=False):
    """
    Generate data and estimate the SDM for one Monte Carlo replicate.

    If fix_rho=True the spatial parameters rho1/rho2 are fixed at their
    true values during estimation (useful for checking beta/gamma stability
    in isolation from SAR misspecification).

    Returns
    -------
    dict with estimated parameters, impacts, and convergence flag,
    or None if estimation failed.
    """
    y, X, Z = generate_data(true_params, W1, W2, Gamma, rng)

    # Standardise y (as in the real pipeline)
    y_mean = float(y.mean())
    y_std  = float(y.std())
    y_s    = (y - y_mean) / y_std

    if fix_rho:
        # Fix rho1/rho2 at true values: set arctanh bounds tightly around truth
        # by supplying a custom wrapper that injects the true rho into the params
        rho1_true  = true_params['rho1']
        rho2_true  = true_params['rho2']
        ar1        = np.arctanh(rho1_true)
        ar2        = np.arctanh(rho2_true)

        n, k = X.shape
        p    = Z.shape[1]

        # OLS init for beta_aug
        X_aug    = np.hstack([X, W1 @ X])
        ols_beta = np.linalg.lstsq(X_aug, y_s, rcond=None)[0]
        resid    = y_s - X_aug @ ols_beta
        s2       = float(np.var(resid))

        from scipy.optimize import minimize

        def neg_mll_fixed(params_free):
            # Insert fixed rho params back in
            full = np.concatenate([[ar1, ar2], params_free])
            val, grad = neg_mll_and_grad(full, y_s, X, X, W1, W2, Gamma, Z)
            return val, grad[2:]   # return gradient for free params only

        x0_free = np.zeros(2 + 2*k + p)
        x0_free[0] = np.log(max(s2 * 0.8, 1e-6))
        x0_free[1] = np.log(max(s2 * 0.2, 1e-6))
        x0_free[2:2+2*k] = ols_beta

        result = minimize(neg_mll_fixed, x0_free, method='L-BFGS-B', jac=True,
                          options={'maxiter': 2000, 'ftol': 1e-12, 'gtol': 1e-7})

        params_hat = np.concatenate([[ar1, ar2], result.x])
        converged  = result.success

    else:
        result    = estimate(y_s, X, Z, W1, W2, Gamma, verbose=False)
        params_hat = result.x
        converged  = result.success

    if not np.isfinite(params_hat).all():
        return None

    k = X.shape[1]
    p = Z.shape[1]

    # Back-transform to original y scale.
    # Estimation was on y_s = (y - y_mean) / y_std, so:
    #   variances scale by y_std^2, linear coefficients scale by y_std,
    #   rho1/rho2 are scale-invariant.
    rho1_hat  = float(np.tanh(params_hat[0]))
    beta_hat  = float(params_hat[4])     * y_std
    theta_hat = float(params_hat[4 + k]) * y_std

    direct, indirect, total = _impacts(rho1_hat, beta_hat, theta_hat, W1_eigs)

    return {
        'rho1':      rho1_hat,
        'rho2':      float(np.tanh(params_hat[1])),
        'sig2e':     float(np.exp(params_hat[2])) * y_std ** 2,
        'sig2u':     float(np.exp(params_hat[3])) * y_std ** 2,
        'beta':      beta_hat,
        'theta':     theta_hat,
        'gamma':     float(params_hat[4 + 2*k])   * y_std,
        'direct':    direct,
        'indirect':  indirect,
        'total':     total,
        'neg_logL':  float(result.fun),
        'converged': bool(converged),
    }


# ══════════════════════════════════════════════════════════════════
# 4.  SIMULATION LOOP
# ══════════════════════════════════════════════════════════════════

def run_simulation(cfg):
    """
    Run the full Monte Carlo study.

    Parameters
    ----------
    cfg : argparse.Namespace   parsed command-line arguments

    Returns
    -------
    results_df : DataFrame with one row per successful replicate
    summary_df : DataFrame with bias, RMSE, mean estimate per parameter
    """
    true_params = {
        'rho1':  cfg.rho1,
        'rho2':  cfg.rho2,
        'beta':  cfg.beta,
        'theta': cfg.theta,
        'gamma': cfg.gamma,
        'sig2e': cfg.sig2e,
        'sig2u': cfg.sig2u,
    }

    print(f"\n{'='*60}")
    print(f"  Two-Level SDM — Monte Carlo Simulation Study")
    print(f"{'='*60}")
    print(f"  Iterations    : {cfg.n_iter}")
    print(f"  Grid          : {cfg.n_hex_rows} × {cfg.n_hex_cols} = "
          f"{cfg.n_hex_rows * cfg.n_hex_cols} hex cells")
    print(f"  Obs per hex   : {cfg.n_per_hex}  ->  n ~= "
          f"{cfg.n_hex_rows * cfg.n_hex_cols * cfg.n_per_hex}")
    print(f"  W1 KNN k      : {cfg.k_w1}")
    print(f"  Fix rho       : {cfg.fix_rho}")
    print(f"\n  True parameters:")
    for k, v in true_params.items():
        print(f"    {k:<8} = {v}")

    # ── Build fixed spatial structure ─────────────────────────────
    # The hex grid, W2, and Gamma are fixed across all replicates.
    # Only X, Z, y are redrawn each iteration.
    rng_struct = np.random.default_rng(cfg.seed)
    centroids  = make_hex_grid(cfg.n_hex_rows, cfg.n_hex_cols)
    m          = len(centroids)

    # Draw observation locations once — fixed across replicates
    # (so variation comes only from X, Z, eps, u — not from geometry)
    obs_coords, hex_ids = scatter_observations(
        centroids, cfg.n_per_hex, rng=rng_struct
    )
    n = len(obs_coords)

    W1    = build_w1(obs_coords, k=cfg.k_w1)
    W2    = build_w2(centroids)
    Gamma = build_gamma(hex_ids, m)

    # Eigenvalues of W1 — computed once, reused for impact formulas each replicate
    W1_eigs = np.linalg.eigvals(W1.toarray()).real

    print(f"\n  Spatial matrices:")
    print(f"    n={n}  m={m}  W1.nnz={W1.nnz}  W2.nnz={W2.nnz}")

    # Check W1 cross-hex links
    n_cross = 0
    for i in range(n):
        for j in W1.getrow(i).indices:
            if hex_ids[i] != hex_ids[j]:
                n_cross += 1
    print(f"    W1 cross-hex links: {n_cross} ({100*n_cross/W1.nnz:.1f}% of all links)")

    # ── Monte Carlo loop ──────────────────────────────────────────
    print(f"\n  Running {cfg.n_iter} replications...\n")

    records   = []
    n_failed  = 0

    for it in range(cfg.n_iter):
        rng_it = np.random.default_rng(cfg.seed + it + 1)
        res = run_one(true_params, W1, W2, Gamma, rng_it, W1_eigs, fix_rho=cfg.fix_rho)

        if res is None:
            n_failed += 1
            if (it + 1) % 50 == 0:
                print(f"  iter {it+1:4d}/{cfg.n_iter}  "
                      f"(failures so far: {n_failed})")
            continue

        res['iter'] = it + 1
        records.append(res)

        if (it + 1) % 50 == 0:
            conv_rate = np.mean([r['converged'] for r in records])
            rho1_hat  = np.mean([r['rho1']     for r in records])
            rho2_hat  = np.mean([r['rho2']     for r in records])
            print(f"  iter {it+1:4d}/{cfg.n_iter}  "
                  f"conv={conv_rate:.2f}  "
                  f"rho1={rho1_hat:+.3f}  rho2={rho2_hat:+.3f}  "
                  f"failures={n_failed}")

    results_df = pd.DataFrame(records)

    if len(results_df) == 0:
        print("\n  ERROR: all replications failed.")
        return None, None

    # ── Summary statistics ────────────────────────────────────────
    true_direct, true_indirect, true_total = _impacts(
        cfg.rho1, cfg.beta, cfg.theta, W1_eigs
    )

    PARAMS = {
        'rho1':     cfg.rho1,
        'rho2':     cfg.rho2,
        'beta':     cfg.beta,
        'theta':    cfg.theta,
        'gamma':    cfg.gamma,
        'sig2e':    cfg.sig2e,
        'sig2u':    cfg.sig2u,
        'direct':   true_direct,
        'indirect': true_indirect,
        'total':    true_total,
    }

    summary_rows = []
    for param, true_val in PARAMS.items():
        if param not in results_df.columns:
            continue
        estimates = results_df[param].values
        bias      = float(np.mean(estimates - true_val))
        rmse      = float(np.sqrt(np.mean((estimates - true_val)**2)))
        mean_est  = float(np.mean(estimates))
        sd_est    = float(np.std(estimates))
        p25       = float(np.percentile(estimates, 25))
        p75       = float(np.percentile(estimates, 75))
        summary_rows.append({
            'parameter': param,
            'true':      true_val,
            'mean':      round(mean_est, 4),
            'sd':        round(sd_est,   4),
            'p25':       round(p25,      4),
            'p75':       round(p75,      4),
            'bias':      round(bias,     4),
            'rmse':      round(rmse,     4),
            'rel_bias':  round(bias / abs(true_val) * 100 if true_val != 0 else np.nan, 2),
        })

    summary_df = pd.DataFrame(summary_rows).set_index('parameter')

    conv_rate = float(results_df['converged'].mean())
    n_ok      = len(results_df)

    print(f"\n{'='*60}")
    print(f"  RESULTS  ({n_ok}/{cfg.n_iter} converged, "
          f"{n_failed} failed)")
    print(f"{'='*60}")
    print(f"\n  Convergence rate: {conv_rate:.1%}")
    print(f"\n  {'Param':<8} {'True':>7} {'Mean':>8} {'SD':>7} "
          f"{'Bias':>8} {'RMSE':>8} {'Rel.bias%':>10}")
    print(f"  {'-'*60}")
    for param, row in summary_df.iterrows():
        print(f"  {param:<8} {row['true']:>7.4f} {row['mean']:>8.4f} "
              f"{row['sd']:>7.4f} {row['bias']:>8.4f} {row['rmse']:>8.4f} "
              f"{row['rel_bias']:>9.1f}%")

    return results_df, summary_df


# ══════════════════════════════════════════════════════════════════
# 5.  PLOTS
# ══════════════════════════════════════════════════════════════════

def plot_results(results_df, summary_df, true_params, out_prefix='simulation'):
    """
    Generate summary plots:
      1. Distribution of each parameter estimate (histogram + true value line)
      2. Bias and RMSE bar chart
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
    except ImportError:
        print("matplotlib not available — skipping plots.")
        return

    BG    = '#FAFAF8'; PANEL = '#FFFFFF'; GRID  = '#E5E7EB'
    TEXT  = '#111827'; MUTED = '#6B7280'; RED   = '#DC2626'

    plt.rcParams.update({
        'font.family':      'sans-serif',
        'font.sans-serif':  ['Arial', 'DejaVu Sans'],
        'text.color':       TEXT, 'axes.labelcolor': TEXT,
        'xtick.color':      MUTED, 'ytick.color': MUTED,
        'axes.spines.top':   False, 'axes.spines.right': False,
    })

    PARAMS = ['rho1', 'rho2', 'beta', 'theta', 'gamma', 'sig2e', 'sig2u',
              'direct', 'indirect', 'total']
    COLORS = {
        'rho1': '#2563EB', 'rho2': '#7C3AED',
        'beta': '#059669', 'theta': '#0891B2', 'gamma': '#D97706',
        'sig2e': '#6B7280', 'sig2u': '#9CA3AF',
        'direct': '#BE185D', 'indirect': '#B45309', 'total': '#0F766E',
    }
    LABELS = {
        'rho1': r'$\hat{\rho}_1$',    'rho2': r'$\hat{\rho}_2$',
        'beta': r'$\hat{\beta}$',     'theta': r'$\hat{\theta}$',
        'gamma': r'$\hat{\gamma}$',
        'sig2e': r'$\hat{\sigma}^2_\varepsilon$',
        'sig2u': r'$\hat{\sigma}^2_u$',
        'direct': r'Direct',  'indirect': r'Indirect', 'total': r'Total',
    }

    # ── Figure 1: Parameter distributions ────────────────────────
    ncols = 4
    nrows = 3
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 10), facecolor=BG)
    fig.patch.set_facecolor(BG)
    plt.subplots_adjust(left=0.05, right=0.97, top=0.88, bottom=0.10,
                        hspace=0.50, wspace=0.30)

    for idx, param in enumerate(PARAMS):
        row, col = divmod(idx, ncols)
        ax = axes[row, col]
        for sp in ['left', 'bottom']:
            ax.spines[sp].set_color(GRID); ax.spines[sp].set_linewidth(0.8)
        ax.set_facecolor(PANEL)
        ax.tick_params(labelsize=8, length=3, color=GRID)
        ax.grid(axis='y', color=GRID, linewidth=0.5, zorder=0)

        vals     = results_df[param].values
        color    = COLORS[param]
        true_val = true_params[param]

        ax.hist(vals, bins=30, color=color, alpha=0.80,
                edgecolor='white', linewidth=0.4, zorder=3)
        ax.axvline(true_val, color=RED, linewidth=1.5, zorder=5,
                   label=f'True = {true_val:.2f}')
        ax.axvline(vals.mean(), color=TEXT, linewidth=1.0, linestyle='--',
                   zorder=4, alpha=0.7, label=f'Mean = {vals.mean():.3f}')

        ax.set_title(LABELS[param], fontsize=11, color=TEXT, pad=6)
        ax.text(0.97, 0.95,
                f'true={true_val:.2f}\n'
                f'bias={summary_df.loc[param,"bias"]:+.3f}\n'
                f'rmse={summary_df.loc[param,"rmse"]:.3f}',
                transform=ax.transAxes, fontsize=7.5, color=MUTED,
                va='top', ha='right',
                bbox=dict(facecolor=PANEL, edgecolor=GRID,
                          boxstyle='round,pad=0.3', linewidth=0.5))

    # Hide unused axes
    for idx in range(len(PARAMS), nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row, col].set_visible(False)

    fig.text(0.05, 0.96, 'Monte Carlo — parameter estimate distributions',
             fontsize=13, fontweight='bold', color=TEXT, va='top')
    fig.text(0.05, 0.935,
             f'n = {len(results_df)} replications.  '
             'Red line = true value.  Dashed = mean estimate.',
             fontsize=8.5, color=MUTED, va='top')

    fig.savefig(f'{out_prefix}_distributions.png',
                dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"  Saved -> {out_prefix}_distributions.png")

    # ── Figure 2: Bias and RMSE bar chart ────────────────────────
    fig2, (ax_b, ax_r) = plt.subplots(1, 2, figsize=(11, 4.5), facecolor=BG)
    fig2.patch.set_facecolor(BG)
    plt.subplots_adjust(left=0.08, right=0.97, top=0.80,
                        bottom=0.12, wspace=0.35)

    param_labels = [f"{LABELS[p]}\n(true={true_params[p]:.2f})" for p in PARAMS]
    x_pos        = np.arange(len(PARAMS))
    bar_colors   = [COLORS[p] for p in PARAMS]

    for ax, metric, title in [
        (ax_b, 'bias', 'Bias'),
        (ax_r, 'rmse', 'RMSE'),
    ]:
        for sp in ['left', 'bottom']:
            ax.spines[sp].set_color(GRID); ax.spines[sp].set_linewidth(0.8)
        ax.set_facecolor(PANEL)
        ax.tick_params(labelsize=8.5, length=3, color=GRID)
        ax.grid(axis='y', color=GRID, linewidth=0.5, zorder=0)

        vals = [summary_df.loc[p, metric] for p in PARAMS]
        bars = ax.bar(x_pos, vals, color=bar_colors, alpha=0.82,
                      width=0.6, zorder=3, linewidth=0)

        if metric == 'bias':
            ax.axhline(0, color=MUTED, linewidth=0.8, zorder=1)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(param_labels, fontsize=9)
        ax.set_title(title, fontsize=11, fontweight='bold',
                     color=TEXT, pad=8, loc='left')

    fig2.text(0.08, 0.96, 'Monte Carlo — bias and RMSE summary',
              fontsize=13, fontweight='bold', color=TEXT, va='top')
    fig2.text(0.08, 0.93,
              f'n = {len(results_df)} replications.',
              fontsize=8.5, color=MUTED, va='top')

    fig2.savefig(f'{out_prefix}_bias_rmse.png',
                 dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close(fig2)
    print(f"  Saved -> {out_prefix}_bias_rmse.png")


# ══════════════════════════════════════════════════════════════════
# 6.  MAIN
# ══════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description='Monte Carlo simulation study for the Two-Level SDM')
    p.add_argument('--n_iter',     type=int,   default=1000)
    p.add_argument('--n_per_hex',  type=int,   default=10)
    p.add_argument('--n_hex_rows', type=int,   default=10)
    p.add_argument('--n_hex_cols', type=int,   default=10)
    p.add_argument('--rho1',       type=float, default=0.18)
    p.add_argument('--rho2',       type=float, default=0.36)
    p.add_argument('--beta',       type=float, default=0.50)
    p.add_argument('--theta',      type=float, default=0.20)
    p.add_argument('--gamma',      type=float, default=0.40)
    p.add_argument('--sig2e',      type=float, default=0.30)
    p.add_argument('--sig2u',      type=float, default=0.30)
    p.add_argument('--k_w1',       type=int,   default=4)
    p.add_argument('--fix_rho',    action='store_true')
    p.add_argument('--seed',       type=int,   default=0)
    p.add_argument('--out_csv',    type=str,   default='Results/simulation_results.csv')
    p.add_argument('--out_prefix', type=str,   default='Vizualizace/simulation')
    p.add_argument('--plot',       action='store_true')
    return p.parse_args()


if __name__ == '__main__':
    cfg = parse_args()

    results_df, summary_df = run_simulation(cfg)

    if results_df is not None:
        results_df.to_csv(cfg.out_csv, index=False)
        print(f"\n  Full results saved -> {cfg.out_csv}")

        if cfg.plot:
            print("\n  Generating plots...")
            true_params = {p: summary_df.loc[p, 'true'] for p in summary_df.index}
            plot_results(results_df, summary_df, true_params, cfg.out_prefix)
