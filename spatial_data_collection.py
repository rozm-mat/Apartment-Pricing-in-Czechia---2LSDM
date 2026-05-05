"""
spatial_data_collection.py
==========================
Two tasks in one pass:

  1. OSM extraction — reads the Czech .pbf dump and writes:
       Data/amenities.gpkg    (Point)      bars, cafes, schools, hospitals, …
       Data/stops.gpkg        (Point)      bus stops and train stations
       Data/roads_line.gpkg   (LineString) road segments for network analysis

  2. Geocoding — loads Data/flats_2024_2025.csv, cleans price/size fields,
     geocodes every address via Nominatim (rate-limited, checkpoint/resume),
     and writes:
       Data/flats_geocoded.gpkg  (Point)

Usage
-----
    python spatial_data_collection.py
    python spatial_data_collection.py --pbf Data/other_dump.osm.pbf
    python spatial_data_collection.py --skip-osm        # geocoding only
    python spatial_data_collection.py --skip-geocoding  # OSM only
"""

import sys
import os
import re
import argparse
import logging

import osmium
import pandas as pd
import geopandas as gpd
from shapely.geometry import LineString
import geopy
from geopy.extra.rate_limiter import RateLimiter

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Paths & constants ─────────────────────────────────────────────────────────

OSM_PBF   = "Data/czech-republic-251112.osm.pbf"
FLATS_CSV = "Data/flats_2024_2025.csv"
GEO_CKPT  = "Data/geocoding_checkpoint.csv"

AMENITY_GROUPS = {
    "food":    ["bar", "cafe", "pub", "restaurant", "fast_food"],
    "educ":    ["college", "kindergarten", "university", "school"],
    "culture": ["cinema", "theatre", "nightclub"],
    "other":   ["hospital", "pharmacy", "library", "police",
                "post_office", "fire_station"],
}
ALL_AMENITIES = [tag for tags in AMENITY_GROUPS.values() for tag in tags]

ROAD_TYPES = {
    "residential", "tertiary", "secondary",
    "primary", "motorway", "motorway_link",
}


# ══════════════════════════════════════════════════════════════════════════════
# 1.  OSM handlers
# ══════════════════════════════════════════════════════════════════════════════

class AmenityHandler(osmium.SimpleHandler):
    def __init__(self, wanted):
        super().__init__()
        self._wanted = set(wanted)
        self.rows = []

    def node(self, n):
        tag = n.tags.get("amenity")
        if tag in self._wanted:
            self.rows.append({
                "id":      n.id,
                "amenity": tag,
                "name":    n.tags.get("name"),
                "lat":     n.location.lat,
                "lon":     n.location.lon,
            })


class StopHandler(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.rows = []

    def node(self, n):
        if n.tags.get("highway") == "bus_stop":
            self.rows.append({
                "id": n.id, "name": n.tags.get("name"),
                "lat": n.location.lat, "lon": n.location.lon,
                "type": "bus",
            })
        elif n.tags.get("railway") in {"halt", "stop", "station"}:
            self.rows.append({
                "id": n.id, "name": n.tags.get("name"),
                "lat": n.location.lat, "lon": n.location.lon,
                "type": "train",
            })


class RoadHandler(osmium.SimpleHandler):
    """Extracts OSM ways as LineString geometries (x=lon, y=lat for Shapely)."""
    def __init__(self, wanted_types):
        super().__init__()
        self._wanted = set(wanted_types)
        self.rows = []

    def way(self, w):
        if w.tags.get("highway") not in self._wanted:
            return
        coords = [
            (n.location.lon, n.location.lat)
            for n in w.nodes
            if n.location.valid()
        ]
        if len(coords) < 2:
            return
        self.rows.append({
            "id":        w.id,
            "name":      w.tags.get("name"),
            "road_type": w.tags.get("highway"),
            "oneway":    w.tags.get("oneway"),
            "geometry":  LineString(coords),
        })


# ══════════════════════════════════════════════════════════════════════════════
# 2.  OSM extraction
# ══════════════════════════════════════════════════════════════════════════════

def extract_osm(pbf_path):
    log.info("── OSM extraction ───────────────────────────────────────────")

    # Amenities
    log.info("Extracting amenities …")
    handler = AmenityHandler(ALL_AMENITIES)
    handler.apply_file(pbf_path)
    am_df = pd.DataFrame(handler.rows)
    am_gdf = gpd.GeoDataFrame(
        am_df,
        geometry=gpd.points_from_xy(am_df["lon"], am_df["lat"]),
        crs="EPSG:4326",
    )
    am_gdf.to_file("Data/amenities.gpkg", driver="GPKG")
    log.info(f"  amenities : {len(am_gdf):,}  → Data/amenities.gpkg")

    # Transport stops
    log.info("Extracting transport stops …")
    handler = StopHandler()
    handler.apply_file(pbf_path)
    st_df = pd.DataFrame(handler.rows)
    st_gdf = gpd.GeoDataFrame(
        st_df,
        geometry=gpd.points_from_xy(st_df["lon"], st_df["lat"]),
        crs="EPSG:4326",
    )
    st_gdf.to_file("Data/stops.gpkg", driver="GPKG")
    log.info(f"  stops     : {len(st_gdf):,}  → Data/stops.gpkg")

    # Road network  — needs locations=True so way-nodes carry coordinates
    log.info("Extracting road network …")
    handler = RoadHandler(ROAD_TYPES)
    handler.apply_file(pbf_path, locations=True)
    rd_gdf = gpd.GeoDataFrame(handler.rows, crs="EPSG:4326")
    rd_gdf.to_file("Data/roads_line.gpkg", driver="GPKG")
    log.info(f"  roads     : {len(rd_gdf):,} ways  → Data/roads_line.gpkg")


# ══════════════════════════════════════════════════════════════════════════════
# 3.  Cleaning helpers
# ══════════════════════════════════════════════════════════════════════════════

def _clean_price(value):
    if not value:
        return None
    value = str(value).split("Kč")[0]
    value = re.sub(r"[^\d]", "", value)
    return int(value) if value else None


def _clean_size(value):
    if not value:
        return None
    value = str(value).split("m")[0]
    value = re.sub(r"[^\d.]", "", value)
    return float(value) if value else None


# ══════════════════════════════════════════════════════════════════════════════
# 4.  Geocoding
# ══════════════════════════════════════════════════════════════════════════════

def _save_checkpoint(done, path):
    pd.DataFrame(
        [(addr, lat, lon) for addr, (lat, lon) in done.items()],
        columns=["address", "lat", "lon"],
    ).to_csv(path, index=False, encoding="utf-8")


def geocode_flats(flats_csv, out_path):
    log.info("── Geocoding ────────────────────────────────────────────────")

    df = pd.read_csv(flats_csv, encoding="utf-8")

    df["price_clean"]        = df["price"].apply(_clean_price)
    df["price_per_m2_clean"] = df["price_per_m2"].apply(_clean_price)
    df["size_m2"]            = df["podlahová_plocha"].apply(_clean_size)

    drop = ["price_per_m2", "price", "stav_koupelny", "stav_kuchyně",
            "id_zakázky", "poznámka_k_ceně"]
    df.drop(columns=[c for c in drop if c in df.columns], inplace=True)

    # Resume from checkpoint
    done = {}
    if os.path.exists(GEO_CKPT):
        cp = pd.read_csv(GEO_CKPT, encoding="utf-8")
        done = {row.address: (row.lat, row.lon) for row in cp.itertuples()}
        log.info(f"  checkpoint: {len(done)} addresses already geocoded")

    geolocator = geopy.Nominatim(user_agent="Diplomka_SDM")
    geocode = RateLimiter(
        geolocator.geocode,
        min_delay_seconds=1.1,
        error_wait_seconds=10,
        swallow_exceptions=True,
    )

    lats, lons = [], []
    newly_done = 0
    n_total = len(df)

    for i, addr in enumerate(df["address"]):
        if addr in done:
            lat, lon = done[addr]
        else:
            loc = geocode(str(addr))
            lat = loc.latitude  if loc else None
            lon = loc.longitude if loc else None
            done[addr] = (lat, lon)
            newly_done += 1

            if newly_done % 50 == 0:
                _save_checkpoint(done, GEO_CKPT)
                log.info(f"  {i + 1}/{n_total} geocoded …")

        lats.append(lat)
        lons.append(lon)

    _save_checkpoint(done, GEO_CKPT)  # final flush before writing

    df["lat"] = lats
    df["lon"]  = lons

    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs="EPSG:4326",
    ).dropna(subset=["price_clean", "lat", "lon"]).reset_index(drop=True)

    gdf.to_file(out_path, driver="GPKG")
    log.info(f"  saved {len(gdf):,} geocoded flats  → {out_path}")

    if os.path.exists(GEO_CKPT):
        os.remove(GEO_CKPT)


# ══════════════════════════════════════════════════════════════════════════════
# 5.  Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--pbf", default=OSM_PBF,
                    help=f"Path to the .osm.pbf file (default: {OSM_PBF})")
    ap.add_argument("--flats", default=FLATS_CSV,
                    help=f"Path to scraped flats CSV (default: {FLATS_CSV})")
    ap.add_argument("--skip-osm",        action="store_true",
                    help="Skip OSM extraction, run geocoding only")
    ap.add_argument("--skip-geocoding",  action="store_true",
                    help="Skip geocoding, run OSM extraction only")
    args = ap.parse_args()

    if not args.skip_osm:
        if not os.path.exists(args.pbf):
            sys.exit(f"ERROR: OSM file not found: {args.pbf}")
        extract_osm(args.pbf)

    if not args.skip_geocoding:
        if not os.path.exists(args.flats):
            sys.exit(f"ERROR: Flats CSV not found: {args.flats}")
        geocode_flats(args.flats, "Data/flats_geocoded.gpkg")


if __name__ == "__main__":
    main()
