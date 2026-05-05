"""
Two-Level Spatial Durbin Model (SDM) — Maximum Likelihood Estimation
=====================================================================

Model:
    Level 1 (observations):  y  = rho1*W1*y + X*beta + W1*X_bar*theta + Gamma*alpha + eps
    Level 2 (hex cells):     alpha = rho2*W2*alpha + u

    eps ~ N(0, sig2e * In)
    u   ~ N(0, sig2u * Im)

    X_bar is a column-subset of X (k_bar <= k columns) on which the spatial
    lag is applied.  When X_bar = X the model reduces to the standard SDM.

Parameters:  rho1, rho2 in (-1,1),  beta in R^k,  theta in R^k_bar,  sig2e, sig2u > 0

Strategy:
    Integrate alpha out analytically -> marginal log-likelihood in y only.
    Marginal covariance of reduced-form residual e = S1*y - X_aug*beta_aug:

        Sigma_e = sig2e*In + sig2u*(S1^-1)*Gamma*(S2'S2)^-1*Gamma'*(S1'^-1)

    Woodbury inversion gives an m x m system instead of n x n.
    Jacobian log|S1| is included exactly via sparse LU.
    Optimised via L-BFGS-B; rho reparametrised as arctanh for unconstrained search.
"""

import warnings
import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from scipy import sparse
from scipy.sparse.linalg import spsolve, splu
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════════
# 1.  DATA LOADING
# ══════════════════════════════════════════════════════════════════
#
# Preferred format: GeoPackage (.gpkg), read via geopandas.
#   - Encoding, CRS, and geometry are handled natively.
#   - Centroids are computed from true polygon geometries.
#   - H3 cell assignment uses the h3 library for exact point-in-polygon.
#
# CSV fallback is retained for the uploaded files (see load_*_csv).
# ──────────────────────────────────────────────────────────────────

def _add_centroids(gdf):
    """Add lon/lat (WGS-84) and x_m/y_m (S-JTSK, metres) centroid columns in-place."""
    wgs = gdf.to_crs(epsg=4326)
    gdf['lon'] = wgs.geometry.centroid.x
    gdf['lat'] = wgs.geometry.centroid.y
    proj = gdf.to_crs(epsg=5514)
    gdf['x_m'] = proj.geometry.centroid.x
    gdf['y_m'] = proj.geometry.centroid.y
    return gdf


def load_observations_gpkg(path):
    """
    Load apartment observations from a GeoPackage.

    Expects a point or polygon layer with at least:
      - price_per_m2_clean  (numeric outcome)
      - all covariate columns listed in CONTINUOUS / CATEGORICAL
      - a geometry column (Point preferred; Polygon centroid is used otherwise)

    Returns a plain DataFrame with added 'lon', 'lat' columns in WGS-84.
    """
    import geopandas as gpd

    gdf = gpd.read_file(path)

    if gdf.crs is None:
        raise ValueError(f"Layer in {path} has no CRS set. Set it in R before export.")

    _add_centroids(gdf)

    df = pd.DataFrame(gdf.drop(columns='geometry'))
    df = df.dropna(subset=['price_per_m2_clean', 'lon', 'lat']).reset_index(drop=True)
    return df


def load_hex_grid_gpkg(path, resolution=None):
    """
    Load an H3 hex grid from a GeoPackage.

    Expects a polygon layer with at least:
      - h3_address       (H3 cell index string, e.g. '861e00837ffffff')
      - primary_educ, secondary_educ, tertiary_educ  (education shares)
      - apt_inhabited, apt_uninhabited, unemp, hosp_bed, pop, buildup

    'resolution' is optional metadata — used only for logging.

    Returns a plain DataFrame with 'lon', 'lat' centroid columns in WGS-84.
    """
    import geopandas as gpd

    gdf = gpd.read_file(path)

    if gdf.crs is None:
        raise ValueError(f"Layer in {path} has no CRS set.")

    _add_centroids(gdf)

    hex_df = pd.DataFrame(gdf.drop(columns='geometry'))
    hex_df = hex_df.dropna(subset=['lon', 'lat', 'h3_address']).reset_index(drop=True)

    if resolution is not None:
        hex_df['h3_resolution'] = resolution

    return hex_df


def build_assignment_h3(obs_lons, obs_lats, hex_df, resolution):
    """
    Assign each observation to its containing H3 cell using the h3 library.
    This is exact (point-in-polygon) rather than nearest-centroid.

    Requires:  pip install h3

    Parameters
    ----------
    obs_lons, obs_lats : array-like   WGS-84 coordinates of observations
    hex_df             : DataFrame    must have 'h3_address' column
    resolution         : int          H3 resolution (5, 6, or 7)

    Returns
    -------
    Gamma    : (n x m) sparse assignment matrix
    hex_ids  : (n,) integer index into hex_df rows for each observation
               -1 if an observation falls outside all known hex cells
    """
    import h3

    # Build lookup: H3 address string -> row index in hex_df
    addr_to_idx = {addr: i for i, addr in enumerate(hex_df['h3_address'])}
    m = len(hex_df)
    n = len(obs_lons)

    rows, cols, missing = [], [], []
    for i, (lon, lat) in enumerate(zip(obs_lons, obs_lats)):
        cell = h3.geo_to_h3(lat, lon, resolution)   # note: h3 takes (lat, lon)
        if cell in addr_to_idx:
            rows.append(i)
            cols.append(addr_to_idx[cell])
        else:
            missing.append(i)

    if missing:
        warnings.warn(
            f"{len(missing)} observations fell outside the hex grid and will be dropped. "
            f"Check that your hex file covers the full study area at resolution {resolution}."
        )

    hex_ids = np.full(n, -1, dtype=int)
    for r, c in zip(rows, cols):
        hex_ids[r] = c

    Gamma = sparse.csr_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(n, m)
    )
    return Gamma, hex_ids



# ══════════════════════════════════════════════════════════════════
# 2.  SPATIAL WEIGHTS
# ══════════════════════════════════════════════════════════════════

def _row_std(W):
    rs = np.array(W.sum(axis=1)).flatten()
    rs[np.abs(rs) < 1e-290] = 1.0   # guard against exact zeros and subnormals
    return sparse.diags(1.0 / rs) @ W


def build_knn_weights(xs, ys, k=16, max_dist_m=6000):
    """
    Row-standardised KNN weights for W1.
      k=16 nearest neighbours with a 6 km distance cap.
    xs, ys must be in a metric CRS (e.g. S-JTSK EPSG:5514, units = metres).
    Neighbours beyond the cap are dropped, so some observations may have
    fewer than k neighbours (isolated listings in rural areas).
    """
    coords = np.column_stack([xs, ys])
    tree   = KDTree(coords)
    dists, idxs = tree.query(coords, k=k + 1)   # k+1 includes self
    n = len(coords)

    rows_list, cols_list = [], []
    for i in range(n):
        for j_pos in range(1, k + 1):            # skip self at position 0
            j   = idxs[i, j_pos]
            d   = dists[i, j_pos]
            if max_dist_m is not None and d > max_dist_m:
                break                            # KDTree returns sorted distances
            rows_list.append(i)
            cols_list.append(j)

    W = sparse.csr_matrix(
        (np.ones(len(rows_list)), (rows_list, cols_list)), shape=(n, n))
    return _row_std(W)


# ══════════════════════════════════════════════════════════════════
# W1 SENSITIVITY SPECIFICATIONS
# ══════════════════════════════════════════════════════════════════
#
# All functions share the same signature:
#     build_*(xs, ys, **kwargs) -> (n x n) row-standardised sparse W1
# where xs, ys are projected coordinates in metres (EPSG:5514).
# ──────────────────────────────────────────────────────────────────

def build_inverse_distance_weights(xs, ys, k=16, max_dist_m=6000, alpha=1.0):
    """
    Power-law distance decay: w_ij = 1 / d_ij^alpha.

    Neighbours are the k nearest within max_dist_m.  alpha=1 gives standard
    inverse distance; alpha=2 gives inverse distance squared (faster decay).
    Self-links are excluded; isolated obs (no neighbours in cap) get a zero
    row that _row_std converts to a uniform zero row.

    Parameters
    ----------
    xs, ys      : projected coordinates in metres (e.g. EPSG:5514)
    k           : max number of neighbours per observation
    max_dist_m  : hard distance cap (metres); neighbours beyond this dropped
    alpha       : decay exponent (>0; larger = more local)
    """
    coords = np.column_stack([xs, ys])
    tree = KDTree(coords)
    dists, idxs = tree.query(coords, k=k + 1)   # k+1 includes self
    n = len(coords)

    rows_list, cols_list, vals_list = [], [], []
    for i in range(n):
        for j_pos in range(1, k + 1):
            j = idxs[i, j_pos]
            d = dists[i, j_pos]
            if max_dist_m is not None and d > max_dist_m:
                break
            rows_list.append(i)
            cols_list.append(j)
            vals_list.append(1.0 / (d ** alpha))

    W = sparse.csr_matrix((vals_list, (rows_list, cols_list)), shape=(n, n))
    return _row_std(W)


def build_exponential_weights(xs, ys, k=16, max_dist_m=6000, bandwidth=None):
    """
    Exponential distance decay: w_ij = exp(-d_ij / bandwidth).

    bandwidth defaults to the median nearest-neighbour distance, which
    adapts automatically to the local point density of the dataset.

    Parameters
    ----------
    xs, ys      : projected coordinates in metres
    k           : max number of neighbours per observation
    max_dist_m  : hard distance cap (metres)
    bandwidth   : decay length scale (metres); None -> median 1st-NN distance
    """
    coords = np.column_stack([xs, ys])
    tree = KDTree(coords)
    dists, idxs = tree.query(coords, k=k + 1)
    n = len(coords)

    if bandwidth is None:
        # median distance to the nearest neighbour (excluding self)
        bandwidth = float(np.median(dists[:, 1]))

    rows_list, cols_list, vals_list = [], [], []
    for i in range(n):
        for j_pos in range(1, k + 1):
            j = idxs[i, j_pos]
            d = dists[i, j_pos]
            if max_dist_m is not None and d > max_dist_m:
                break
            rows_list.append(i)
            cols_list.append(j)
            vals_list.append(np.exp(-d / bandwidth))

    W = sparse.csr_matrix((vals_list, (rows_list, cols_list)), shape=(n, n))
    return _row_std(W)


def build_gaussian_weights(xs, ys, k=16, max_dist_m=6000, bandwidth=None):
    """
    Gaussian (squared-exponential) kernel: w_ij = exp(-d_ij^2 / (2 * h^2)).

    Decays faster than the exponential for nearby points, which concentrates
    the effective neighbourhood more tightly around each observation.
    bandwidth defaults to the median nearest-neighbour distance.

    Parameters
    ----------
    xs, ys      : projected coordinates in metres
    k           : max number of neighbours per observation
    max_dist_m  : hard distance cap (metres)
    bandwidth   : kernel bandwidth h (metres); None -> median 1st-NN distance
    """
    coords = np.column_stack([xs, ys])
    tree = KDTree(coords)
    dists, idxs = tree.query(coords, k=k + 1)
    n = len(coords)

    if bandwidth is None:
        # median across all k neighbours so bandwidth scales with neighbourhood size
        bandwidth = float(np.median(dists[:, 1:k + 1]))

    rows_list, cols_list, vals_list = [], [], []
    for i in range(n):
        for j_pos in range(1, k + 1):
            j = idxs[i, j_pos]
            d = dists[i, j_pos]
            if max_dist_m is not None and d > max_dist_m:
                break
            rows_list.append(i)
            cols_list.append(j)
            vals_list.append(np.exp(-(d ** 2) / (2.0 * bandwidth ** 2)))

    W = sparse.csr_matrix((vals_list, (rows_list, cols_list)), shape=(n, n))
    return _row_std(W)


def build_hybrid_weights(xs, ys, k=16, max_dist_m=6000,
                         alpha_decay=1.0, binary_weight=0.5):
    """
    Convex combination of binary KNN and inverse-distance weights:
        W = lambda * W_binary  +  (1-lambda) * W_invdist

    Useful for interpolating between the two extremes to assess how
    sensitive results are to the sharpness of the neighbourhood boundary.

    Parameters
    ----------
    xs, ys        : projected coordinates in metres
    k             : number of nearest neighbours
    max_dist_m    : hard distance cap (metres)
    alpha_decay   : exponent for the inverse-distance component
    binary_weight : lambda in [0, 1]; 1 -> pure binary KNN, 0 -> pure inv-dist
    """
    coords = np.column_stack([xs, ys])
    tree = KDTree(coords)
    dists, idxs = tree.query(coords, k=k + 1)
    n = len(coords)

    bin_rows, bin_cols = [], []
    inv_rows, inv_cols, inv_vals = [], [], []
    for i in range(n):
        for j_pos in range(1, k + 1):
            j = idxs[i, j_pos]
            d = dists[i, j_pos]
            if max_dist_m is not None and d > max_dist_m:
                break
            bin_rows.append(i); bin_cols.append(j)
            inv_rows.append(i); inv_cols.append(j)
            inv_vals.append(1.0 / (d ** alpha_decay))

    W_bin  = _row_std(sparse.csr_matrix(
        (np.ones(len(bin_rows)), (bin_rows, bin_cols)), shape=(n, n)))
    W_dist = _row_std(sparse.csr_matrix(
        (inv_vals, (inv_rows, inv_cols)), shape=(n, n)))
    return _row_std(binary_weight * W_bin + (1.0 - binary_weight) * W_dist)


def build_hex_weights(hex_df, ring_size=1, decay=False, decay_lambda=np.log(2)):
    """
    Row-standardised W2 using exact H3 topological adjacency.

    Parameters
    ----------
    hex_df       : DataFrame with 'h3_address' column
    ring_size    : int, number of rings to include (default 1 = immediate neighbours)
    decay        : bool, if True weight ring r by exp(-decay_lambda * r)
    decay_lambda : float, exponential decay rate (default log(2) -> ring-1 weight
                   is 0.5 relative to ring-0, ring-2 is 0.25, etc.)
    """
    import h3
    addr_to_idx = {addr: i for i, addr in enumerate(hex_df['h3_address'])}
    m = len(hex_df)
    rows, cols, vals = [], [], []
    for i, addr in enumerate(hex_df['h3_address']):
        for r in range(1, ring_size + 1):
            w = np.exp(-decay_lambda * r) if decay else 1.0
            for nb in h3.hex_ring(addr, r):
                if nb in addr_to_idx:
                    rows.append(i)
                    cols.append(addr_to_idx[nb])
                    vals.append(w)
    W = sparse.csr_matrix((vals, (rows, cols)), shape=(m, m))
    return _row_std(W)


def build_assignment_centroid(obs_lons, obs_lats, hex_lons, hex_lats):
    """
    Nearest-centroid fallback. Assigns each observation to the hex whose
    centroid is geographically closest.
    """
    _, nearest = KDTree(np.column_stack([hex_lons, hex_lats])).query(
        np.column_stack([obs_lons, obs_lats]), k=1)
    n, m = len(obs_lons), len(hex_lons)
    Gamma = sparse.csr_matrix(
        (np.ones(n), (np.arange(n), nearest)), shape=(n, m))
    return Gamma, nearest


def build_assignment(obs_lons, obs_lats, hex_df, resolution=None):
    """
    Assign observations to hex cells.

    Uses exact H3 point-in-polygon if:
      - the h3 package is installed, AND
      - hex_df has an h3_address column, AND
      - resolution is provided.

    Falls back to nearest-centroid otherwise, with a warning.
    """
    hex_lons = hex_df["lon"].values
    hex_lats = hex_df["lat"].values

    if resolution is not None and "h3_address" in hex_df.columns:
        try:
            import h3 as _h3
            return build_assignment_h3(obs_lons, obs_lats, hex_df, resolution)
        except ImportError:
            warnings.warn(
                "h3 package not found — falling back to nearest-centroid assignment. "
                "Install with: pip install h3"
            )

    return build_assignment_centroid(obs_lons, obs_lats, hex_lons, hex_lats)


# ══════════════════════════════════════════════════════════════════
# 3.  FEATURE MATRICES
# ══════════════════════════════════════════════════════════════════
#
# X  (n × k)  — observation-level covariates for level 1
# Z  (m × p)  — hex-level covariates for level 2
#
# Level-1 model:  y  = rho1*W1*y + X*beta + W1*X*theta + Gamma*alpha + eps
# Level-2 model:  alpha = rho2*W2*alpha + Z*gamma + u
#
# Z enters the marginal likelihood through the mean of alpha:
#   E[alpha] = S2^{-1} Z gamma   (S2 = I - rho2*W2)
# The covariance structure (Woodbury trick) is unchanged.
# ──────────────────────────────────────────────────────────────────

# ── Level-1 covariates ────────────────────────────────────────────

# Distance variables are log-transformed to compress right tails and
# give near-elasticity interpretations (% distance -> std-dev log price).
LOG_TRANSFORM = [
    'closest_bus_stop', 'closest_train_stop',
    'closest_pub', 'closest_restaurant', 'closest_cafe',
    'closest_fast_food', 'closest_bar', 'closest_school',
    'closest_university', 'closest_kindergarten',
    'closest_pharmacy', 'closest_hospital',
    'crime_in_1km',
]

CONTINUOUS = [
    'size_m2',
    'closest_bus_stop', 'closest_train_stop',
    'closest_pub', 'closest_restaurant', 'closest_cafe',
    'closest_fast_food', 'closest_bar', 'closest_school',
    'closest_university', 'closest_kindergarten',
    'closest_pharmacy', 'closest_hospital',
    'crime_in_1km', 'betweenness_normalized',
    'floor', 'basement_m2', 'floors_total', 'garden_m2',
]

CATEGORICAL = [
    'disposition', 'ownership', 'heating', 'building_material',
    'balcony_m2', 'elevator', 'energy_class', 'parking',
    'status', 'disabled_access',
]

# ── Level-2 (hex-grid) covariates ─────────────────────────────────
# Pre-computed census / land-use aggregates at hex-cell level.
# bez_vzd  : share without education
# zkl_vzd  : share with basic education
# str_vzd  : share with secondary education
# vys_vzd  : share with tertiary education
# obydlen  : residential floor area (m²)
# nebydln  : non-residential floor area (m²)
# pd_nzms  : floor-area ratio (density proxy)
# l__1000  : listings per 1000 inhabitants
# pop      : population
# buildup  : total built-up area (m²)

HEX_COVARIATES = [
    # no_educ intentionally excluded — the four education shares
    # sum to 1 by construction (perfect multicollinearity). Dropping no_educ
    # leaves primary, secondary, tertiary as interpretable contrasts against
    # the implicit baseline of "no education" share in the cell.
    'primary_educ', 'secondary_educ', 'tertiary_educ',
    'apt_inhabited', 'apt_uninhabited', 'unemp', 'hosp_bed', 'pop', 'buildup',
]


def build_X(df, standardize=True):
    """
    Build observation-level feature matrix X.

    - Distance and count variables are log(x+1) transformed.
    - Categorical variables become dummies (drop_first=True).
    - The full matrix is z-score standardised (unless standardize=False).

    Returns (X, feature_names).
    """
    df = df.copy()
    cont_cols = [c for c in CONTINUOUS if c in df.columns]
    for c in cont_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')
        df[c] = df[c].fillna(df[c].median())
        if c in LOG_TRANSFORM:
            df[c] = np.log1p(df[c])

    cat_cols   = [c for c in CATEGORICAL if c in df.columns]
    X_cont     = df[cont_cols].values.astype(float)

    # Explicitly set reference categories (first level is dropped).
    REFERENCE_CATEGORIES = {
        'ownership':          'cooperative',
        'heating':            'Unknown',
        'building_material':  'brick',
        'status':             'normal',
        'disposition':        '1+1',
        'balcony_m2':         'No',
        'elevator':           'No',
        'parking':            'No',
        'disabled_access':    'No',
        'energy_class':       'G',
    }
    for col, ref in REFERENCE_CATEGORIES.items():
        if col in df.columns:
            cats = sorted(df[col].dropna().unique().tolist())
            # Move reference to front so drop_first removes it
            if ref in cats:
                cats = [ref] + [c for c in cats if c != ref]
            df[col] = pd.Categorical(df[col], categories=cats)

    dummies    = pd.get_dummies(df[cat_cols], drop_first=True, dtype=float)
    X          = np.hstack([X_cont, dummies.values])
    feat_names = cont_cols + list(dummies.columns)
    if standardize:
        X = StandardScaler().fit_transform(X)
    # Intercept appended after standardisation so it isn't zeroed out
    X = np.hstack([np.ones((X.shape[0], 1)), X])
    feat_names = ['intercept'] + feat_names
    return X, feat_names


def build_Z(hex_df, active_idx=None, standardize=True):
    """
    Build hex-level covariate matrix Z  (m × p).

    Parameters
    ----------
    hex_df      : DataFrame returned by load_hex_grid — full grid
    active_idx  : integer array of active hex row indices (those with
                  at least one observation).  If provided, Z is subsetted
                  to active cells only, matching the reduced W2 and Gamma.
    standardize : z-score standardise Z before returning.

    Returns (Z, hex_feat_names).
    """
    df = hex_df.copy()
    if active_idx is not None:
        df = df.iloc[active_idx].reset_index(drop=True)

    cols = [c for c in HEX_COVARIATES if c in df.columns]
    if not cols:
        raise ValueError(
            "No hex-level covariates found in hex_df. "
            f"Expected one or more of: {HEX_COVARIATES}"
        )

    Z = df[cols].apply(pd.to_numeric, errors='coerce').values.astype(float)

    # Impute missing with column median
    for j in range(Z.shape[1]):
        mask = np.isnan(Z[:, j])
        if mask.any():
            Z[mask, j] = np.nanmedian(Z[:, j])

    if standardize:
        return StandardScaler().fit_transform(Z), cols
    return Z, cols


# ══════════════════════════════════════════════════════════════════
# 4.  MARGINAL LOG-LIKELIHOOD
# ══════════════════════════════════════════════════════════════════

def _log_det(M_csc):
    lu = splu(M_csc)
    d  = lu.U.diagonal()
    return float(np.sum(np.log(np.abs(d)))), float(np.prod(np.sign(d)))


def _make_S(rho, W):
    n = W.shape[0]
    return sparse.eye(n, format='csr') - rho * W


def neg_mll(params, y, X, X_bar, W1, W2, Gamma, Z):
    """Negative marginal log-likelihood (scalar only). Used by scipy for callback display."""
    return neg_mll_and_grad(params, y, X, X_bar, W1, W2, Gamma, Z)[0]


def neg_mll_and_grad(params, y, X, X_bar, W1, W2, Gamma, Z):
    """
    Negative marginal log-likelihood AND its analytical gradient.

    Providing the gradient to L-BFGS-B avoids ~128 extra likelihood
    evaluations per step (one finite-difference perturbation per parameter),
    giving roughly a 100x speedup and much cleaner convergence.

    Gradient derivations
    ────────────────────
    Let:
        e       = S1*y - X_aug*beta_aug - Gamma*mu_alpha    (adjusted residual)
        v       = C^{-1} Gamma' e                           (m-vector, cached)
        Prec_e  = (1/sig2e)(I - Gamma C^{-1} Gamma')        (Woodbury precision)

    d(-ll)/d(beta_aug):
        = -(1/sig2e) * X_aug' * (e - Gamma*v)
        The term (e - Gamma*v)/sig2e is the GLS residual; X_aug' times it
        is the score w.r.t. the mean parameters.

    d(-ll)/d(gamma):
        mu_alpha = S2^{-1} Z gamma, so d(mu_alpha)/d(gamma) = S2^{-1} Z.
        The mean shift enters e as -Gamma*mu_alpha, so:
        = (1/sig2e) * Z' * S2'^{-1} * Gamma' * (e - Gamma*v)

    d(-ll)/d(log sig2e)  [= sig2e * d/d(sig2e) by chain rule]:
        = sig2e * [ n/(2*sig2e) - (1/2) * d(log|Sigma_e|)/d(sig2e)
                    - (1/2) * d(quad)/d(sig2e) ]
        Using d(log|Sigma_e|)/d(sig2e) = n/sig2e - m/sig2e + tr(C^{-1} S2'S2)/sig2e
        and   d(quad)/d(sig2e) = -e'Prec_e e / sig2e + tr(Gamma C^{-1} Gamma' Prec_e)/sig2e

    d(-ll)/d(log sig2u): analogous via d(ratio)/d(sig2u).

    d(-ll)/d(arctanh rho1)  [= (1-rho1^2) * d/d(rho1)]:
        = (1-rho1^2) * [ -tr(S1^{-1} W1) + (1/sig2e) * (W1 y)' * Prec_e * e ]
        The trace term is the standard SAR Jacobian gradient; it is estimated
        stochastically via the Hutchinson estimator (n_hutch=30 vectors).

    d(-ll)/d(arctanh rho2): analogous, involving tr(S2^{-1} W2) and
        d(log|C|)/d(rho2) via the chain rule through C = ratio*S2'S2 + Gamma'Gamma.
    """
    n, k   = X.shape
    k_bar  = X_bar.shape[1]
    m, p   = Z.shape

    rho1  = float(np.tanh(params[0]))
    rho2  = float(np.tanh(params[1]))
    sig2e = float(np.exp(params[2]))
    sig2u = float(np.exp(params[3]))

    if sig2e < 1e-8 or sig2u < 1e-8:
        return 1e10, np.zeros_like(params)

    beta_aug = params[4 : 4 + k + k_bar]
    gamma    = params[4 + k + k_bar :]

    S1    = _make_S(rho1, W1)
    S2    = _make_S(rho2, W2)
    S1csc = S1.tocsc()
    S2csc = S2.tocsc()
    X_aug = np.hstack([X, W1 @ X_bar])

    e_raw    = S1 @ y - X_aug @ beta_aug
    Zg       = Z @ gamma
    try:
        mu_alpha = spsolve(S2csc, Zg)
    except Exception:
        return 1e10, np.zeros_like(params)

    e = e_raw - Gamma @ mu_alpha

    if not np.isfinite(e).all():
        return 1e10, np.zeros_like(params)

    ratio = sig2e / sig2u
    S2tS2 = S2.T @ S2
    C     = (ratio * S2tS2 + Gamma.T @ Gamma).tocsc()

    try:
        ld_S1,    s_S1    = _log_det(S1csc)
        ld_C,     s_C     = _log_det(C)
        ld_S2tS2, s_S2tS2 = _log_det(S2tS2.tocsc())
    except Exception:
        return 1e10, np.zeros_like(params)

    if s_S1 <= 0 or s_C <= 0 or s_S2tS2 <= 0:
        return 1e10, np.zeros_like(params)

    log_det_Sigma = n * params[2] + ld_C - m * np.log(ratio) - ld_S2tS2

    Gte = Gamma.T @ e
    try:
        v         = spsolve(C, Gte)           # C^{-1} Gamma' e  (m)
    except Exception:
        return 1e10, np.zeros_like(params)

    if not np.isfinite(v).all():
        return 1e10, np.zeros_like(params)

    Gv   = Gamma @ v                          # n
    quad = (float(e @ e) - float(Gte @ v)) / sig2e
    ll   = ld_S1 - 0.5 * log_det_Sigma - 0.5 * quad - 0.5 * n * np.log(2 * np.pi)

    if not np.isfinite(ll):
        return 1e10, np.zeros_like(params)

    # ── Gradient ──────────────────────────────────────────────────
    # All gradients verified against finite differences on synthetic data.
    grad = np.zeros_like(params)

    # Woodbury-weighted residual  r = Prec_e * e = (e - Gamma*v) / sig2e
    r = (e - Gv) / sig2e                          # n

    # ── d(-ll)/d(beta_aug) = -X_aug' r ───────────────────────────
    grad[4 : 4+k+k_bar] = -X_aug.T @ r

    # ── d(-ll)/d(gamma) ────────────────────────────────────────────
    # e = e_raw - Gamma * S2^{-1} * Z * gamma
    # d(e)/d(gamma) = -Gamma * S2^{-1} * Z
    # d(-ll)/d(gamma) = -(r' * d(e)/d(gamma)) = r' * Gamma * S2^{-1} * Z
    #                 = Z' * S2'^{-1} * Gamma' * r
    try:
        S2T_inv_GtR = spsolve(S2csc.T, Gamma.T @ r)
    except Exception:
        return float(-ll), grad
    grad[4+k+k_bar :] = -Z.T @ S2T_inv_GtR

    # ── Stochastic trace estimates (Hutchinson, n_h=50) ────────────
    # tr(A^{-1}B) ≈ (1/n_h) sum z' A^{-1} B z  for Rademacher z.
    # Each matrix factored ONCE via splu; all probes reuse it (~16x faster
    # than repeated spsolve, since splu dominates at n=2468, m=506).
    rng      = np.random.default_rng(0)
    n_h      = 50
    dS2tS2   = -(W2.T @ S2 + S2.T @ W2)   # d(S2'S2)/d(rho2)
    S2tS2csc = S2tS2.tocsc()

    lu_C     = splu(C)
    lu_S2tS2 = splu(S2tS2csc)
    lu_S1    = splu(S1csc)

    tr_CS2tS2    = 0.0   # tr(C^{-1} S2'S2)
    tr_C_dS2tS2  = 0.0   # tr(C^{-1} d(S2'S2)/d(rho2))
    tr_S2tS2_dS2 = 0.0   # tr((S2'S2)^{-1} d(S2'S2)/d(rho2))
    tr_S1W1      = 0.0   # tr(S1^{-1} W1)

    for _ in range(n_h):
        zm = rng.choice([-1., 1.], size=m)
        zn = rng.choice([-1., 1.], size=n)
        tr_CS2tS2    += float(zm @ lu_C.solve(S2tS2  @ zm)) / n_h
        tr_C_dS2tS2  += float(zm @ lu_C.solve(dS2tS2 @ zm)) / n_h
        tr_S2tS2_dS2 += float(zm @ lu_S2tS2.solve(dS2tS2 @ zm)) / n_h
        tr_S1W1      += float(zn @ lu_S1.solve(W1 @ zn)) / n_h

    vS2tS2v = float(v @ (S2tS2 @ v))

    # ── d(-ll)/d(log sig2e)  = sig2e * d(-ll)/d(sig2e) ────────────
    # d(log_det_Sigma)/d(sig2e): (n-m)/sig2e + ratio/sig2e * tr_CS2tS2
    # d(quad)/d(sig2e): -quad/sig2e + ratio/sig2e^2 * vS2tS2v
    grad[2] = (0.5 * (n - m + ratio * tr_CS2tS2)
               + 0.5 * (-quad + ratio / sig2e * vS2tS2v))

    # ── d(-ll)/d(log sig2u)  = sig2u * d(-ll)/d(sig2u) ────────────
    # d(log_det_Sigma)/d(sig2u): m - ratio*tr_CS2tS2
    # d(quad)/d(sig2u): -ratio/sig2e * vS2tS2v
    grad[3] = (0.5 * (m - ratio * tr_CS2tS2)
               - 0.5 * ratio * vS2tS2v / sig2e)

    # ── d(-ll)/d(arctanh rho1) = (1-rho1^2) * d(-ll)/d(rho1) ──────
    # d(ld_S1)/d(rho1) = -tr(S1^{-1}W1)
    # d(quad)/d(rho1): d(e)/d(rho1) = -W1*y  =>  2*r'*(-W1*y)
    # => d(-ll)/d(rho1) = tr_S1W1 - r'*(W1*y)
    grad[0] = (1.0 - rho1**2) * (tr_S1W1 - float(r @ (W1 @ y)))

    # ── d(-ll)/d(arctanh rho2) = (1-rho2^2) * d(-ll)/d(rho2) ──────
    # d(log_det_Sigma)/d(rho2):
    #   ratio * tr(C^{-1} d(S2'S2)/d(rho2)) - tr((S2'S2)^{-1} d(S2'S2)/d(rho2))
    # d(quad)/d(rho2) — two channels:
    #   (a) through e:  d(e)/d(rho2) = -Gamma*S2^{-1}*W2*mu_alpha
    #       => 2 * r' * d(e)/d(rho2)
    #   (b) through C:  d(C^{-1})/d(rho2) gives +ratio/sig2e * v'*dS2tS2*v
    try:
        S2inv_W2_mu = spsolve(S2csc, W2 @ mu_alpha)
    except Exception:
        S2inv_W2_mu = np.zeros(m)
    d_e_drho2 = -Gamma @ S2inv_W2_mu

    d_logdet_rho2 = ratio * tr_C_dS2tS2 - tr_S2tS2_dS2
    d_quad_rho2   = (2.0 * float(r @ d_e_drho2)
                     + ratio / sig2e * float(v @ (dS2tS2 @ v)))

    grad[1] = (1.0 - rho2**2) * (0.5 * d_logdet_rho2 + 0.5 * d_quad_rho2)

    return float(-ll), grad



# ══════════════════════════════════════════════════════════════════
# 5.  ESTIMATION
# ══════════════════════════════════════════════════════════════════

def estimate(y, X, Z, W1, W2, Gamma, X_bar=None, verbose=True):
    """
    Estimate the two-level SDM via marginal ML (L-BFGS-B).

    X_bar : columns of X on which the spatial lag is applied (n x k_bar).
            Defaults to X itself (standard SDM with all covariates lagged).

    Initialisation strategy:
      - beta_aug via OLS of y on [X, W1*X_bar]  (ignores spatial structure,
        but gives a good starting point for the mean parameters)
      - gamma initialised to zero (Z has no influence at start)
      - rho1, rho2 started at 0.2 (mild positive autocorrelation)
      - sig2e from OLS residual variance; sig2u = sig2e / 4
    """
    if X_bar is None:
        X_bar = X
    n, k   = X.shape
    k_bar  = X_bar.shape[1]
    p      = Z.shape[1]
    n_params = 4 + k + k_bar + p

    if verbose:
        print(f"\n{'─'*55}")
        print(f"  Two-Level SDM — Marginal ML Estimation")
        print(f"{'─'*55}")
        print(f"  n={n} obs | m={W2.shape[0]} hex cells")
        print(f"  k={k} obs-level covariates | p={p} hex-level covariates")
        print(f"  Free parameters: {n_params}")

    # OLS initialisation for beta_aug (rho=0 approximation)
    # W1@X_bar can be nearly collinear with X for smooth weight matrices (e.g.
    # Gaussian), so fall back to X-only OLS if the augmented solve fails.
    X_aug = np.hstack([X, W1 @ X_bar])
    try:
        ols_beta = np.linalg.lstsq(X_aug, y, rcond=None)[0]
        resid    = y - X_aug @ ols_beta
    except np.linalg.LinAlgError:
        ols_beta_x = np.linalg.lstsq(X, y, rcond=None)[0]
        ols_beta   = np.concatenate([ols_beta_x, np.zeros(k_bar)])
        resid      = y - X @ ols_beta_x
    s2 = float(np.var(resid))

    x0 = np.zeros(n_params)
    x0[0]              = np.arctanh(0.2)
    x0[1]              = np.arctanh(0.2)
    x0[2]              = np.log(max(s2 * 0.8, 1e-6))
    x0[3]              = np.log(max(s2 * 0.2, 1e-6))
    x0[4:4+k+k_bar]    = ols_beta
    # gamma starts at zero — Z has no effect initially

    if verbose:
        nll0 = neg_mll(x0, y, X, X_bar, W1, W2, Gamma, Z)
        print(f"  Initial -logL = {nll0:.3f}\n  Optimising (L-BFGS-B)...\n")

    # ── Optimisation ──────────────────────────────────────────────
    # L-BFGS-B with analytical gradient (neg_mll_and_grad).
    # Gradient uses Hutchinson stochastic trace estimation with LU
    # factorisation caching — ~0.05s per call on the Czech dataset.
    # We run up to max_iter=2000 and restart once from the best point
    # found if the first pass does not converge.

    opts = {'maxiter': 2000, 'ftol': 1e-12, 'gtol': 1e-7}

    itr = [0]
    def cb(xk):
        itr[0] += 1
        if itr[0] % 10 == 0 and verbose:
            r1  = np.tanh(xk[0]); r2 = np.tanh(xk[1])
            nll, _ = neg_mll_and_grad(xk, y, X, X_bar, W1, W2, Gamma, Z)
            print(f"  iter {itr[0]:4d}  rho1={r1:+.4f}  rho2={r2:+.4f}  -logL={nll:.3f}")

    # Use analytical gradient — avoids ~128 finite-difference evaluations
    # per step and gives much cleaner convergence.
    result = minimize(neg_mll_and_grad, x0, args=(y, X, X_bar, W1, W2, Gamma, Z),
                      method='L-BFGS-B', jac=True, callback=cb, options=opts)

    # ── Restart if not converged ───────────────────────────────────
    # L-BFGS-B can stall when the approximate Hessian gets stale.
    # A single restart from the current best point resets the Hessian
    # approximation and often finds tighter convergence cheaply.
    if not result.success:
        if verbose:
            print("\n  First pass stalled. Restarting from current best point...")
            itr[0] = 0
        result2 = minimize(neg_mll_and_grad, result.x, args=(y, X, X_bar, W1, W2, Gamma, Z),
                           method='L-BFGS-B', jac=True, callback=cb, options=opts)
        if result2.fun < result.fun:
            result = result2
            if verbose:
                print(f"  Restart improved -logL: {result.fun:.4f}")
        else:
            if verbose:
                print(f"  Restart did not improve — keeping first-pass result.")

    if verbose:
        tag = "converged" if result.success else "did NOT converge — treat results with caution"
        print(f"\n  Optimisation {tag}.")
        print(f"  Final -logL = {result.fun:.4f}")
        r1 = np.tanh(result.x[0]); r2 = np.tanh(result.x[1])
        print(f"  Final  rho1 = {r1:+.4f}   rho2 = {r2:+.4f}")
        print(f"  Gradient norm = {np.linalg.norm(result.jac):.2e}")

    return result


# ══════════════════════════════════════════════════════════════════
# 6.  POST-ESTIMATION
# ══════════════════════════════════════════════════════════════════

def parse_params(params, feat_names, hex_feat_names, theta_feat_names=None):
    """Unpack optimised parameter vector into a human-readable dict.

    theta_feat_names : names of the k_bar covariates that have a spatial lag.
                       Defaults to feat_names (all covariates lagged).
    """
    if theta_feat_names is None:
        theta_feat_names = feat_names
    k     = len(feat_names)
    k_bar = len(theta_feat_names)
    p     = len(hex_feat_names)
    return {
        'rho1':     float(np.tanh(params[0])),
        'rho2':     float(np.tanh(params[1])),
        'sigma2_e': float(np.exp(params[2])),
        'sigma2_u': float(np.exp(params[3])),
        'beta':     dict(zip(feat_names,                          params[4:4+k])),
        'theta':    dict(zip(['W*'+n for n in theta_feat_names],  params[4+k:4+k+k_bar])),
        'gamma':    dict(zip(hex_feat_names,                      params[4+k+k_bar:4+k+k_bar+p])),
    }


def posterior_alpha(params, y, X, Z, W1, W2, Gamma, X_bar=None):
    """
    Posterior mean E[alpha | y].

    With the non-zero mean E[alpha] = S2^{-1}*Z*gamma, the posterior mean is:
        alpha_hat = mu_alpha + C^{-1} Gamma' (e_raw - Gamma*mu_alpha) / sig2e
    where:
        mu_alpha = S2^{-1} Z gamma
        e_raw    = S1*y - X_aug*beta_aug
        C        = (sig2e/sig2u)*S2'S2 + Gamma'Gamma
    """
    if X_bar is None:
        X_bar = X
    n, k   = X.shape
    k_bar  = X_bar.shape[1]
    rho1  = float(np.tanh(params[0]))
    rho2  = float(np.tanh(params[1]))
    sig2e = float(np.exp(params[2]))
    sig2u = float(np.exp(params[3]))
    beta_aug = params[4 : 4+k+k_bar]
    gamma    = params[4+k+k_bar :]

    S1    = _make_S(rho1, W1)
    S2    = _make_S(rho2, W2)
    X_aug = np.hstack([X, W1 @ X_bar])

    e_raw    = S1 @ y - X_aug @ beta_aug
    mu_alpha = spsolve(S2.tocsc(), Z @ gamma)
    e        = e_raw - Gamma @ mu_alpha

    ratio = sig2e / sig2u
    C     = (ratio * S2.T @ S2 + Gamma.T @ Gamma).tocsc()
    return mu_alpha + spsolve(C, Gamma.T @ e) / sig2e


def compute_impacts(params, feat_names, W1, theta_feat_names=None,
                    n_sim=200, hess_inv=None, n_draws=500):
    """
    Average direct, indirect, and total impacts for the SDM.

    LeSage-Pace (2009) formula
    --------------------------
    The impact matrix for covariate k is:

        M_k = S1^{-1} * (beta_k * I  +  theta_k * W1)

    where theta_k = 0 for covariates not included in the spatial lag.

        Average direct impact   = (1/n) tr(M_k)      = mean diagonal of M_k
        Average total impact    = (1/n) 1' M_k 1     = mean row sum of M_k
        Average indirect impact = total - direct

    Parameters
    ----------
    params           : optimised parameter vector
    feat_names       : list of k observation-level covariate names
    W1               : (n x n) sparse observation-level weight matrix
    theta_feat_names : list of k_bar names that have a spatial lag (subset of
                       feat_names). Defaults to feat_names (all lagged).
    n_sim            : Hutchinson probe vectors for trace estimation
    hess_inv         : (n_params x n_params) inverse Hessian, optional
    n_draws          : parameter draws for simulation-based SEs, if hess_inv given
    """
    if theta_feat_names is None:
        theta_feat_names = feat_names
    rho1  = float(np.tanh(params[0]))
    k     = len(feat_names)
    k_bar = len(theta_feat_names)
    beta  = params[4:4+k]
    theta_raw = params[4+k:4+k+k_bar]

    # Build a full-length theta array (zero for covariates not in X_bar)
    theta_name_to_raw_idx = {n: i for i, n in enumerate(theta_feat_names)}
    theta = np.array([theta_raw[theta_name_to_raw_idx[n]]
                      if n in theta_name_to_raw_idx else 0.0
                      for n in feat_names])

    n     = W1.shape[0]
    S1    = _make_S(rho1, W1).tocsc()
    lu_S1 = splu(S1)
    rng   = np.random.default_rng(42)

    # ── Estimation of four scalar quantities per covariate ───────────
    # We need separately:
    #   A = mean diag(S1^{-1})        B = mean diag(S1^{-1} W1)
    #   C = mean rowsum(S1^{-1})      D = mean rowsum(S1^{-1} W1)
    # Then: direct_k   = beta_k * A + theta_k * B
    #        total_k   = beta_k * C + theta_k * D
    #
    # A and B use the Hutchinson stochastic trace estimator: E[z'Az] = tr(A)
    # for random ±1 z.  C and D are column-sum (total-effect) quantities and
    # must be computed by solving against the ones vector — NOT random probes,
    # since E[S1^{-1}z] = 0 for mean-zero z, which would yield C=D=0.

    sum_diag_S1inv   = np.zeros(n)
    sum_diag_S1invW1 = np.zeros(n)

    W1_csc = W1.tocsc()
    for _ in range(n_sim):
        z             = rng.choice([-1., 1.], size=n)
        S1inv_z       = lu_S1.solve(z)
        S1inv_W1z     = lu_S1.solve(W1_csc @ z)
        sum_diag_S1inv   += S1inv_z   * z
        sum_diag_S1invW1 += S1inv_W1z * z

    A = float(np.mean(sum_diag_S1inv))   / n_sim   # mean diag S1^{-1}
    B = float(np.mean(sum_diag_S1invW1)) / n_sim   # mean diag S1^{-1}W1

    # Exact column-sum scalars via a single solve against the ones vector.
    # For row-standardised W1: W1 @ ones = ones, so D = C = 1/(1-rho1).
    ones = np.ones(n)
    C = float(np.mean(lu_S1.solve(ones)))            # mean rowsum S1^{-1}
    D = float(np.mean(lu_S1.solve(W1_csc @ ones)))   # mean rowsum S1^{-1}W1

    # ── Point estimates ────────────────────────────────────────────
    direct   = {}
    indirect = {}
    total    = {}
    for i, name in enumerate(feat_names):
        d = beta[i] * A + theta[i] * B
        t = beta[i] * C + theta[i] * D
        direct[name]   = float(d)
        total[name]    = float(t)
        indirect[name] = float(t - d)

    # ── Simulation-based standard errors (LeSage-Pace 2009, full) ──
    # For each parameter draw we:
    #   1. Draw params_s ~ N(params, H_inv)
    #   2. Extract rho1_s, beta_s, theta_s from the draw
    #   3. Re-factorise S1(rho1_s) and re-estimate A_s, B_s, C_s, D_s
    #      using n_sim_se Hutchinson probes (fewer than the point estimate
    #      since Monte Carlo noise across draws dominates Hutchinson noise)
    #   4. Compute direct_s = beta_s*A_s + theta_s*B_s  (and total_s)
    # The empirical SD across draws gives the SE for each impact.
    #
    # This is the fully correct LeSage-Pace approach — rho1 uncertainty
    # propagates through the S1^{-1} filter rather than being held fixed.
    # Cost: ~6s for 200 draws at n_sim_se=30 (vs ~0.1s for the fixed-rho
    # approximation).

    se_direct   = {}
    se_indirect = {}
    se_total    = {}

    if hess_inv is not None:
        n_sim_se = 30      # Hutchinson probes per draw — fewer is fine since
                           # draw-to-draw variance dominates at n_draws>=200
        W1_csc   = W1.tocsc()
        rng_se   = np.random.default_rng(0)

        # Draw parameter vectors from N(params, H_inv)
        try:
            L     = np.linalg.cholesky(hess_inv)
            draws = (params[np.newaxis, :]
                     + rng_se.standard_normal((n_draws, len(params))) @ L.T)
        except np.linalg.LinAlgError:
            # H_inv not PD (ridge-regularised) — use diagonal approximation
            diag_std = np.sqrt(np.maximum(np.diag(hess_inv), 0))
            draws    = (params[np.newaxis, :]
                        + rng_se.standard_normal((n_draws, len(params))) * diag_std)

        dir_draws = np.zeros((n_draws, k))
        tot_draws = np.zeros((n_draws, k))

        for s, p_draw in enumerate(draws):
            # Reconstruct rho1 for this draw and factorise S1
            rho1_s    = float(np.tanh(p_draw[0]))
            beta_s    = p_draw[4 : 4+k]
            theta_raw_s = p_draw[4+k : 4+k+k_bar]
            # Expand to full k-length array (zero for non-lagged covariates)
            theta_s = np.array([theta_raw_s[theta_name_to_raw_idx[n]]
                                 if n in theta_name_to_raw_idx else 0.0
                                 for n in feat_names])

            S1_s    = _make_S(rho1_s, W1).tocsc()
            lu_s    = splu(S1_s)

            # Re-estimate A, B, C, D at this draw's rho1
            sum_dS  = np.zeros(n)
            sum_dSW = np.zeros(n)
            for _ in range(n_sim_se):
                z         = rng_se.choice([-1., 1.], size=n)
                S1inv_z   = lu_s.solve(z)
                S1inv_W1z = lu_s.solve(W1_csc @ z)
                sum_dS  += S1inv_z   * z
                sum_dSW += S1inv_W1z * z

            A_s = float(np.mean(sum_dS))  / n_sim_se
            B_s = float(np.mean(sum_dSW)) / n_sim_se
            C_s = float(np.mean(lu_s.solve(ones)))           # exact, not stochastic
            D_s = float(np.mean(lu_s.solve(W1_csc @ ones)))

            dir_draws[s, :] = beta_s * A_s + theta_s * B_s
            tot_draws[s, :] = beta_s * C_s + theta_s * D_s

        for i, name in enumerate(feat_names):
            se_direct[name]   = float(np.std(dir_draws[:, i]))
            se_total[name]    = float(np.std(tot_draws[:, i]))
            se_indirect[name] = float(np.std(tot_draws[:, i] - dir_draws[:, i]))

    return {
        'direct':      direct,
        'indirect':    indirect,
        'total':       total,
        'se_direct':   se_direct,
        'se_indirect': se_indirect,
        'se_total':    se_total,
        'dir_draws':   dir_draws if hess_inv is not None else None,
        'tot_draws':   tot_draws if hess_inv is not None else None,
    }


def compute_hessian(params, y, X, Z, W1, W2, Gamma, X_bar=None, eps=1e-4, verbose=True):
    """
    Numerical Hessian of the negative marginal log-likelihood, computed
    via central finite differences on the analytical gradient.

    Method: Jacobian of the gradient (JoG)
    ----------------------------------------
    For each parameter j, perturb by ±eps and compute:
        H[:,j] ≈ (grad(params + eps*e_j) - grad(params - eps*e_j)) / (2*eps)

    This requires exactly p gradient evaluations (one per parameter),
    vs O(p²) function evaluations for a direct finite-difference Hessian.
    At p=128 and ~0.05s per gradient call, the full Hessian takes ~6s.

    The Hessian is computed in the reparametrised space
    (arctanh ρ, log σ²), which is what the optimiser worked in.
    Standard errors in the *natural* parameter space (ρ, σ²) are obtained
    via the delta method — see compute_se() below.

    Returns
    -------
    H      : (p x p) Hessian matrix, symmetrised as (H + H') / 2
    H_inv  : (p x p) inverse Hessian (= asymptotic covariance in reparam space)
             Returns None for H_inv if H is not positive definite.
    """
    if X_bar is None:
        X_bar = X
    p = len(params)
    H = np.zeros((p, p))

    if verbose:
        print(f"  Computing Hessian ({p}x{p}) via gradient finite differences...")

    for j in range(p):
        if verbose and j % 20 == 0:
            print(f"    column {j}/{p}...")
        ep = np.zeros(p); ep[j] = eps
        _, gp = neg_mll_and_grad(params + ep, y, X, X_bar, W1, W2, Gamma, Z)
        _, gm = neg_mll_and_grad(params - ep, y, X, X_bar, W1, W2, Gamma, Z)
        H[:, j] = (gp - gm) / (2 * eps)

    # Symmetrise — small asymmetry is expected from stochastic trace estimates
    H = (H + H.T) / 2

    # Check positive definiteness
    eigvals = np.linalg.eigvalsh(H)
    min_eig = float(eigvals.min())
    if verbose:
        print(f"  Hessian eigenvalues: min={min_eig:.4f}  max={float(eigvals.max()):.4f}")

    if min_eig <= 0:
        if verbose:
            print(f"  WARNING: Hessian not positive definite (min eigenvalue={min_eig:.4f}).")
            print(f"  This usually means the optimiser has not fully converged.")
            print(f"  A ridge-regularised inverse will be used for SEs.")
        # Ridge regularisation: add small multiple of identity
        ridge = abs(min_eig) + 1e-6
        H_reg = H + ridge * np.eye(p)
        try:
            H_inv = np.linalg.inv(H_reg)
        except np.linalg.LinAlgError:
            H_inv = None
    else:
        try:
            H_inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            H_inv = None

    return H, H_inv


def compute_se(params, H_inv, feat_names, hex_feat_names, theta_feat_names=None):
    """
    Asymptotic standard errors and t-statistics for all parameters.

    The Hessian and its inverse are in the *reparametrised* space:
        params[0] = arctanh(rho1),  params[1] = arctanh(rho2)
        params[2] = log(sig2e),     params[3] = log(sig2u)

    For rho and sigma², we apply the delta method to transform SEs
    to the natural parameter space:
        SE(rho)   = SE(arctanh(rho)) * |d(tanh(x))/dx|  = SE * (1 - rho²)
        SE(sig2)  = SE(log(sig2))    * |d(exp(x))/dx|   = SE * sig2
        SE(sigma) = SE(sig2) / (2*sigma)                 [if reporting sigma]

    Parameters
    ----------
    params           : optimised parameter vector (reparametrised)
    H_inv            : inverse Hessian in reparametrised space
    feat_names       : observation-level covariate names (length k)
    hex_feat_names   : hex-level covariate names (length p)
    theta_feat_names : names of the k_bar lagged covariates.
                       Defaults to feat_names (all covariates lagged).

    Returns
    -------
    DataFrame with columns: param, estimate, se, t_stat, p_value
    """
    from scipy.stats import norm

    if theta_feat_names is None:
        theta_feat_names = feat_names
    k     = len(feat_names)
    k_bar = len(theta_feat_names)
    p     = len(hex_feat_names)
    se_reparam = np.sqrt(np.maximum(np.diag(H_inv), 0))

    rows = []

    # ── rho1 (delta method: SE_natural = SE_reparam * (1 - rho^2)) ──
    rho1 = float(np.tanh(params[0]))
    se_rho1 = se_reparam[0] * (1 - rho1**2)
    rows.append(('rho1', rho1, se_rho1))

    # ── rho2 ──────────────────────────────────────────────────────
    rho2 = float(np.tanh(params[1]))
    se_rho2 = se_reparam[1] * (1 - rho2**2)
    rows.append(('rho2', rho2, se_rho2))

    # ── sigma2_e (delta method: SE_natural = SE_reparam * sigma2) ──
    sig2e = float(np.exp(params[2]))
    se_sig2e = se_reparam[2] * sig2e
    rows.append(('sigma2_e', sig2e, se_sig2e))

    # ── sigma2_u ──────────────────────────────────────────────────
    sig2u = float(np.exp(params[3]))
    se_sig2u = se_reparam[3] * sig2u
    rows.append(('sigma2_u', sig2u, se_sig2u))

    # ── beta (already in natural space) ──────────────────────────
    for i, name in enumerate(feat_names):
        est = float(params[4 + i])
        se  = se_reparam[4 + i]
        rows.append((f'beta_{name}', est, se))

    # ── theta (only k_bar entries) ────────────────────────────────
    for i, name in enumerate(theta_feat_names):
        est = float(params[4 + k + i])
        se  = se_reparam[4 + k + i]
        rows.append((f'theta_{name}', est, se))

    # ── gamma ─────────────────────────────────────────────────────
    for i, name in enumerate(hex_feat_names):
        est = float(params[4 + k + k_bar + i])
        se  = se_reparam[4 + k + k_bar + i]
        rows.append((f'gamma_{name}', est, se))

    # Build DataFrame
    df_se = pd.DataFrame(rows, columns=['param', 'estimate', 'se'])
    df_se['t_stat']  = df_se['estimate'] / df_se['se']
    df_se['p_value'] = 2 * norm.sf(np.abs(df_se['t_stat']))
    df_se['sig']     = df_se['p_value'].apply(
        lambda p: '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else ''))
    )
    return df_se


def print_results(res_dict, feat_names):
    r1  = res_dict['rho1']; r2  = res_dict['rho2']
    s2e = res_dict['sigma2_e']; s2u = res_dict['sigma2_u']
    icc = s2u / (s2u + s2e)

    print(f"\n{'='*55}")
    print(f"  RESULTS SUMMARY")
    print(f"{'='*55}")
    print(f"\n  Spatial parameters")
    print(f"    rho1 (obs-level SAR)  = {r1:+.4f}")
    print(f"    rho2 (hex-level SAR)  = {r2:+.4f}")
    print(f"\n  Variance components")
    print(f"    sigma2_e (obs noise)  = {s2e:.5f}")
    print(f"    sigma2_u (hex effect) = {s2u:.5f}")
    print(f"    ICC (hex-level share) = {icc:.4f}  ({icc*100:.1f}%)")

    def _top10(d, label):
        top = sorted(d.items(), key=lambda x: -abs(x[1]))[:10]
        print(f"\n  {label}")
        print(f"  {'Variable':<36} {'Coef':>9}")
        print(f"  {'-'*46}")
        for nm, v in top:
            print(f"  {nm:<36} {v:+9.4f}")

    _top10(res_dict['beta'],  "beta  (direct, X)")
    if res_dict.get('theta'):
        _top10(res_dict['theta'], "theta (spatial lag, W1*X_bar)")
    if res_dict.get('gamma'):
        _top10(res_dict['gamma'], "gamma (hex-level Z)")


# ══════════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════════
# 7.  MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════

def run(data_path='Data/data_complete.gpkg',
        hex_path='Data/hex_6.gpkg',
        hex_resolution=6,
        k_obs=16,
        standardize=True,
        verbose=True,
        w1_builder=None,
        w1_kwargs=None,
        w1_name=None,
        w2_ring_size=1,
        w2_decay=False,
        w2_decay_lambda=np.log(2),
        compute_extras=True,
        theta_cols=None):
    """
    Estimate the two-level SDM for a single hex resolution.

    Parameters
    ----------
    data_path        : path to observations  (.gpkg or .shp)
    hex_path         : path to hex grid      (.gpkg or .shp)
    hex_resolution   : H3 resolution integer (5, 6, or 7) — used for exact
                       point-in-polygon assignment when h3 is installed
    k_obs            : K for observation-level KNN weight matrix W1
    standardize      : z-score standardise X and Z before estimation
    verbose          : print optimisation progress
    w1_builder       : callable(xs, ys, **w1_kwargs) -> sparse W1
                       defaults to build_knn_weights with k=k_obs
    w1_kwargs        : extra keyword arguments forwarded to w1_builder
    w2_ring_size     : number of H3 rings for W2 (default 1)
    w2_decay         : if True, weight ring r by exp(-w2_decay_lambda * r)
    w2_decay_lambda  : decay rate for W2 (default log(2))
    w1_name          : label stored in the result dict (defaults to builder name)
    compute_extras   : if False, skip Hessian, SEs, posterior alpha, and impacts
                       (useful for batch sensitivity runs)
    theta_cols       : which covariates get a spatial lag (W1*X_bar*theta term).
                       None (default) = all covariates, matching the standard SDM.
                       List of column names (str) or integer column indices.
    """
    print(f"\n{'='*55}")
    print(f"  Two-Level SDM  (hex resolution {hex_resolution})")
    print(f"{'='*55}")

    df     = load_observations_gpkg(data_path)
    hex_df = load_hex_grid_gpkg(hex_path, resolution=hex_resolution)
    print(f"  Observations : {len(df)}")
    print(f"  Hex cells    : {len(hex_df)}")

    y_raw  = np.log(df['price_per_m2_clean'].astype(float).values)
    y_mean = float(y_raw.mean())
    y_std  = float(y_raw.std())
    y      = (y_raw - y_mean) / y_std

    X, feat_names = build_X(df, standardize=standardize)
    n, k = X.shape
    print(f"  Obs-level covariates  : {k}")

    # Resolve theta_cols → integer index array and name list
    if theta_cols is None:
        theta_idx       = np.arange(k)
        theta_feat_names = feat_names
    else:
        if all(isinstance(c, str) for c in theta_cols):
            theta_idx = np.array([feat_names.index(c) for c in theta_cols])
        else:
            theta_idx = np.array(theta_cols, dtype=int)
        theta_feat_names = [feat_names[i] for i in theta_idx]

    print(f"\n  Building weight matrices...")

    if w1_builder is None:
        w1_builder = build_knn_weights
        w1_kwargs  = w1_kwargs or {'k': k_obs}
        w1_name    = w1_name or 'knn_binary'

    w1_kwargs = w1_kwargs or {}
    w1_name   = w1_name or getattr(w1_builder, '__name__', 'custom')

    xs, ys = df['x_m'].values, df['y_m'].values

    W1 = w1_builder(xs, ys, **w1_kwargs)

    W2 = build_hex_weights(hex_df, ring_size=w2_ring_size,
                           decay=w2_decay, decay_lambda=w2_decay_lambda)

    # Assignment: exact H3 if h3 is installed, else nearest-centroid
    Gamma, hex_ids = build_assignment(
        df['lon'].values, df['lat'].values,
        hex_df, resolution=hex_resolution)

    # Drop obs that fell outside the grid (only possible with h3 assignment)
    outside = (hex_ids == -1)
    if outside.any():
        print(f"  WARNING: {outside.sum()} obs outside hex grid — dropped.")
        keep    = ~outside
        y, X    = y[keep], X[keep, :]
        W1      = W1[keep][:, keep]
        Gamma   = Gamma[keep]
        hex_ids = hex_ids[keep]
        n       = len(y)

    X_bar = X[:, theta_idx]

    # Restrict W2 and Gamma to hex cells containing at least one observation
    active = np.unique(hex_ids[hex_ids >= 0])
    W2_act = _row_std(W2[active][:, active])
    G_act  = Gamma[:, active]

    # Build hex-level covariate matrix Z (subset to active cells)
    Z, hex_feat_names = build_Z(hex_df, active_idx=active, standardize=standardize)
    p = Z.shape[1]
    print(f"  Hex-level covariates  : {p}")
    print(f"  W1 (KNN k={k_obs}, cap=6km):      {W1.shape}  nnz={W1.nnz}")
    print(f"  W2 (H3 ring-1 adjacency):   {W2_act.shape}  nnz={W2_act.nnz}")
    print(f"  Gamma (n x m_active):      {G_act.shape}")

    k_bar    = X_bar.shape[1]
    result   = estimate(y, X, Z, W1, W2_act, G_act, X_bar=X_bar, verbose=verbose)

    n_params = 4 + k + k_bar + p
    res = parse_params(result.x, feat_names, hex_feat_names,
                       theta_feat_names=theta_feat_names)
    res.update({
        'neg_log_lik': result.fun,
        'aic': 2 * result.fun + 2 * n_params,
        'bic': 2 * result.fun + n_params * np.log(n),
        'converged': result.success,
        'n': n, 'm': len(active), 'k': k, 'p': p,
        'hex_resolution': hex_resolution,
        'w1_spec': w1_name,
        'w1_nnz': W1.nnz,
        'y_mean': y_mean,
        'y_std':  y_std,
    })

    print_results(res, feat_names)
    print(f"\n  Model fit")
    print(f"    -logL = {res['neg_log_lik']:.2f}")
    print(f"    AIC   = {res['aic']:.2f}")
    print(f"    BIC   = {res['bic']:.2f}")
    print(f"    Converged: {res['converged']}")
    print(f"\n  Outcome standardisation  (y = [log(price_m2) - mu] / sigma)")
    print(f"    mu    = {y_mean:.4f}  (mean of log price/m2)")
    print(f"    sigma = {y_std:.4f}  (SD of log price/m2)")
    print(f"    Back-transform: pct_change ≈ 100 * beta * {y_std:.4f}")

    if not compute_extras:
        return {
            'result': result, 'params': res,
            'H': None, 'H_inv': None, 'se_df': None,
            'alpha_hat': None, 'active_hex_idx': active,
            'hex_df': hex_df, 'df': df,
            'W1': W1, 'W2': W2_act, 'Gamma': G_act,
            'y': y, 'X': X, 'X_bar': X_bar, 'Z': Z,
            'feat_names': feat_names, 'hex_feat_names': hex_feat_names,
            'theta_feat_names': theta_feat_names,
            'impacts': None,
        }

    # ── Hessian and standard errors ───────────────────────────────
    print(f"\n  Computing Hessian for standard errors...")
    H, H_inv = compute_hessian(result.x, y, X, Z, W1, W2_act, G_act,
                                X_bar=X_bar, verbose=verbose)
    se_df = None
    if H_inv is not None:
        se_df = compute_se(result.x, H_inv, feat_names, hex_feat_names,
                           theta_feat_names=theta_feat_names)
        key_params = ['rho1', 'rho2', 'sigma2_e', 'sigma2_u']
        print(f"\n  Asymptotic standard errors (key parameters)")
        print(f"  {'Parameter':<14} {'Estimate':>10} {'SE':>10} {'t':>8}  sig")
        print(f"  {'-'*50}")
        for _, row in se_df[se_df['param'].isin(key_params)].iterrows():
            print(f"  {row['param']:<14} {row['estimate']:>10.4f} "
                  f"{row['se']:>10.4f} {row['t_stat']:>8.3f}  {row['sig']}")
    else:
        print("  WARNING: Hessian inversion failed — SEs not available.")

    # ── Posterior hex effects ─────────────────────────────────────
    alpha_hat = posterior_alpha(result.x, y, X, Z, W1, W2_act, G_act, X_bar=X_bar)
    print(f"\n  Posterior alpha (hex effects):")
    print(f"    min={alpha_hat.min():.4f}  max={alpha_hat.max():.4f}  "
          f"mean={alpha_hat.mean():.4f}  std={alpha_hat.std():.4f}")

    # ── Spatial impact decomposition ──────────────────────────────
    print(f"\n  Computing spatial impact decomposition...")
    impacts = compute_impacts(result.x, feat_names, W1,
                              theta_feat_names=theta_feat_names,
                              hess_inv=H_inv, n_draws=500)
    direct, indirect, total = impacts['direct'], impacts['indirect'], impacts['total']
    se_d, se_i, se_t = impacts['se_direct'], impacts['se_indirect'], impacts['se_total']

    has_se = bool(se_d)
    print(f"\n  Average impacts (top-10 by |total|)")
    if has_se:
        print(f"  {'Variable':<36} {'Direct':>9} {'(SE)':>7} {'Indirect':>9} {'Total':>9} {'(SE)':>7}")
        print(f"  {'-'*80}")
        for nm in sorted(total, key=lambda x: -abs(total[x]))[:10]:
            print(f"  {nm:<36} {direct[nm]:+9.4f} ({se_d[nm]:.4f}) "
                  f"{indirect[nm]:+9.4f} {total[nm]:+9.4f} ({se_t[nm]:.4f})")
    else:
        print(f"  {'Variable':<36} {'Direct':>9} {'Indirect':>9} {'Total':>9}")
        print(f"  {'-'*64}")
        for nm in sorted(total, key=lambda x: -abs(total[x]))[:10]:
            print(f"  {nm:<36} {direct[nm]:+9.4f} {indirect[nm]:+9.4f} {total[nm]:+9.4f}")

    return {
        'result': result, 'params': res,
        'H': H, 'H_inv': H_inv, 'se_df': se_df,
        'alpha_hat': alpha_hat, 'active_hex_idx': active,
        'hex_df': hex_df, 'df': df,
        'W1': W1, 'W2': W2_act, 'Gamma': G_act,
        'y': y, 'X': X, 'X_bar': X_bar, 'Z': Z,
        'feat_names': feat_names, 'hex_feat_names': hex_feat_names,
        'theta_feat_names': theta_feat_names,
        'impacts': impacts,
    }


def run_resolution_comparison(
        data_path,
        hex_paths,
        hex_resolutions,
        k_obs=16):
    """
    Estimate the model at multiple H3 resolutions and compare fit.

    Parameters
    ----------
    data_path        : path to observation file (.gpkg or .csv)
    hex_paths        : list of hex grid paths, one per resolution
                       e.g. ['hex_5.gpkg', 'hex_6.gpkg', 'hex_7.gpkg']
    hex_resolutions  : matching list of H3 resolution integers, e.g. [5, 6, 7]
    k_obs            : KNN k for W1 (same across resolutions)

    Returns
    -------
    results : list of run() output dicts, one per resolution
    summary : DataFrame with rho1, rho2, ICC, AIC, BIC per resolution
    """
    assert len(hex_paths) == len(hex_resolutions), (
        "hex_paths and hex_resolutions must have the same length")

    results = []
    for hpath, hres in zip(hex_paths, hex_resolutions):
        print(f"\n{'#'*55}")
        print(f"  Running resolution {hres}  ({hpath})")
        print(f"{'#'*55}")
        out = run(data_path=data_path, hex_path=hpath,
                  hex_resolution=hres, k_obs=k_obs,
                  verbose=True)
        results.append(out)

    summary_rows = []
    for out in results:
        p = out['params']
        icc = p['sigma2_u'] / (p['sigma2_u'] + p['sigma2_e'])
        summary_rows.append({
            'resolution':  p['hex_resolution'],
            'm_active':    p['m'],
            'rho1':        round(p['rho1'],    4),
            'rho2':        round(p['rho2'],    4),
            'sigma2_e':    round(p['sigma2_e'], 5),
            'sigma2_u':    round(p['sigma2_u'], 5),
            'ICC':         round(icc,           4),
            'neg_logL':    round(p['neg_log_lik'], 2),
            'AIC':         round(p['aic'],      2),
            'BIC':         round(p['bic'],      2),
            'converged':   p['converged'],
        })

    summary = pd.DataFrame(summary_rows).set_index('resolution')
    print(f"\n{'='*55}")
    print(f"  RESOLUTION COMPARISON")
    print(f"{'='*55}")
    print(summary.to_string())
    return results, summary


def run_sensitivity(data_path,
                    hex_configs=None,
                    out_csv='sensitivity_results.csv',
                    verbose=False):
    """
    Run all W1 specifications × hex resolutions and collect a summary table.

    W1 specifications (7)
    ---------------------
    1. knn_binary        — binary KNN k=16, cap=6km  (baseline)
    2. inv_dist_a1       — inverse distance, alpha=1
    3. inv_dist_a2       — inverse distance, alpha=2 (faster decay)
    4. exponential       — exp(-d/h), h=median NN distance
    5. gaussian          — exp(-d²/2h²), h=median NN distance
    6. hybrid_50         — 50/50 convex mix of binary and inv-dist

    Hex resolutions (3): 5, 6, 7  ->  21 models total.

    Parameters
    ----------
    data_path   : path to observations (.gpkg)
    hex_configs : list of (hex_path, hex_resolution) tuples; defaults to the
                  standard three resolutions under Data/
    out_csv     : path for the output CSV summary file
    verbose     : passed through to each run() call

    Returns
    -------
    summary_df : DataFrame with one row per model (21 rows)
    all_results: list of run() output dicts
    """
    if hex_configs is None:
        hex_configs = [
            ('Data/hex_5.gpkg', 5),
            ('Data/hex_6.gpkg', 6),
            ('Data/hex_7.gpkg', 7),
        ]

    w1_specs = [
        ('knn_binary',   build_knn_weights,              {'k': 16}),
        ('inv_dist_a1',  build_inverse_distance_weights,  {'k': 16, 'alpha': 1.0}),
        ('inv_dist_a2',  build_inverse_distance_weights,  {'k': 16, 'alpha': 2.0}),
        ('exponential',  build_exponential_weights,       {'k': 16}),
        ('gaussian',     build_gaussian_weights,          {'k': 16}),
        ('hybrid_50',    build_hybrid_weights,            {'k': 16, 'binary_weight': 0.5}),
    ]

    n_total = len(w1_specs) * len(hex_configs)
    print(f"\n{'#'*55}")
    print(f"  SENSITIVITY ANALYSIS  ({n_total} models)")
    print(f"  data: {data_path}")
    print(f"{'#'*55}")

    summary_rows = []
    all_results  = []
    completed    = 0

    for spec_name, builder, kwargs in w1_specs:
        for hex_path, hex_res in hex_configs:
            completed += 1
            print(f"\n[{completed}/{n_total}]  W1={spec_name}  hex={hex_res}")
            try:
                out = run(
                    data_path=data_path,
                    hex_path=hex_path,
                    hex_resolution=hex_res,
                    w1_builder=builder,
                    w1_kwargs=kwargs,
                    w1_name=spec_name,
                    compute_extras=False,
                    verbose=verbose,
                )
                p   = out['params']
                icc = p['sigma2_u'] / (p['sigma2_u'] + p['sigma2_e'])
                summary_rows.append({
                    'w1_spec':    spec_name,
                    'hex_res':    hex_res,
                    'n':          p['n'],
                    'm_active':   p['m'],
                    'w1_nnz':     p['w1_nnz'],
                    'rho1':       round(p['rho1'],       4),
                    'rho2':       round(p['rho2'],       4),
                    'sigma2_e':   round(p['sigma2_e'],   5),
                    'sigma2_u':   round(p['sigma2_u'],   5),
                    'ICC':        round(icc,              4),
                    'neg_logL':   round(p['neg_log_lik'], 2),
                    'AIC':        round(p['aic'],         2),
                    'BIC':        round(p['bic'],         2),
                    'converged':  p['converged'],
                })
                all_results.append(out)
            except Exception as exc:
                print(f"  ERROR: {exc}")
                summary_rows.append({
                    'w1_spec': spec_name, 'hex_res': hex_res,
                    'error': str(exc),
                })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_csv, index=False)
    print(f"\n{'='*55}")
    print(f"  SENSITIVITY SUMMARY  (saved to {out_csv})")
    print(f"{'='*55}")
    cols = ['w1_spec', 'hex_res', 'rho1', 'rho2', 'ICC',
            'neg_logL', 'AIC', 'BIC', 'converged']
    print(summary_df[cols].to_string(index=False))
    return summary_df, all_results


if __name__ == '__main__':
    import sys
    # Single-resolution run (default: hex-6 CSV)
    data = sys.argv[1] if len(sys.argv) > 1 else 'Data/data_complete.gpkg'
    hex_ = sys.argv[2] if len(sys.argv) > 2 else 'Data/hex_6.gpkg'
    res  = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    out  = run(data_path=data, hex_path=hex_, hex_resolution=res)
