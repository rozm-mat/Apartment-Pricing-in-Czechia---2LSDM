# Apartment Pricing in Czechia — Two-Level Spatial Durbin Model

Master's thesis project. Estimates the determinants of apartment prices across the Czech Republic using a **Two-Level Spatial Durbin Model (2L-SDM)** that jointly captures spatial autocorrelation at the observation level (individual listings) and at the neighbourhood level (H3 hexagonal grid cells).

---

## Model

```
Level 1 (observations):  y  = ρ₁·W₁·y + X·β + W₁·X̄·θ + Γ·α + ε
Level 2 (hex cells):     α  = ρ₂·W₂·α + Z·γ + u

ε ~ N(0, σ²ₑ·Iₙ)
u ~ N(0, σ²ᵤ·Iₘ)
```

- **ρ₁** — observation-level spatial autoregression (SAR)
- **ρ₂** — hex-level spatial autoregression
- **β** — direct hedonic effects
- **θ** — spatial lag effects (SDM term)
- **γ** — hex-level covariate effects (census, land use)
- **α** — hex random effects, integrated out analytically via Woodbury identity

Estimated by marginal maximum likelihood (L-BFGS-B with analytical gradients). Standard errors via numerical Hessian + delta method; spatial impacts decomposed following LeSage & Pace (2009).

---

## Pipeline

```
1. flats_scrape.py            scrape listings from reas.cz → Data/flats_2024_2025.csv
2. export_geodata.R           export Czech boundary + municipality polygons via RCzechia
3. spatial_data_collection.py OSM extraction (amenities, stops, roads) + Nominatim geocoding
4. data_prep.ipynb            feature engineering, betweenness centrality, H3 hex grid,
                              raster population/built-up extraction, census interpolation
                              → Data/data_fit.gpkg, Data/hex_{5,6,7}.gpkg
5. run_model.py               estimate the benchmark model and save results
6. run_sensitivity_staged.py  two-stage sensitivity analysis across W1 specs and resolutions
7. simulation_study.py        Monte Carlo study of estimator bias, RMSE, and coverage
```

---

## Usage

**Scrape listings**
```bash
python flats_scrape.py
```

**Export R geodata** (requires R + RCzechia)
```r
source("export_geodata.R")
```

**OSM extraction + geocoding**
```bash
python spatial_data_collection.py --pbf Data/czech-republic.osm.pbf
python spatial_data_collection.py --skip-osm        # geocoding only
python spatial_data_collection.py --skip-geocoding  # OSM only
```

**Data preparation**

Run all cells in `data_prep.ipynb`.

**Estimate benchmark model** (H3 resolution 6, exponential kernel, k=12)
```bash
python run_model.py
python run_model.py --res 5 --k 16
python run_model.py --w1 gaussian --bandwidth 800 --out Results/MyRun
```

**Sensitivity analysis**
```bash
python run_sensitivity_staged.py
```

**Simulation study**
```bash
python simulation_study.py --n_iter 500
```

---

## Spatial weight matrices (W1)

| Spec | Description |
|------|-------------|
| `knn_binary` | Binary KNN, row-standardised |
| `exponential` | Exp(-d/h) decay, h = median NN distance |
| `gaussian` | Exp(-d²/2h²) decay |
| `inv_dist` | Power-law 1/dᵅ decay |
| `hybrid` | Convex mix of binary KNN and inverse-distance |

W2 uses exact H3 ring-1 topological adjacency, optionally with exponential ring-distance decay.

---

## Key dependencies

| Package | Purpose |
|---------|---------|
| `geopandas`, `shapely` | spatial data I/O and geometry |
| `osmium` | OSM `.pbf` file parsing |
| `h3` | H3 hexagonal grid assignment |
| `networkx` | road network betweenness centrality |
| `scipy` (sparse, optimize) | sparse linear algebra, L-BFGS-B |
| `rasterstats`, `rasterio` | raster zonal statistics |
| `geopy` | Nominatim geocoding |
| `RCzechia` (R) | Czech administrative and boundary data |
