"""Downloads the road files that cover our images.

Roads come from the US Census Bureau's TIGER/Line "All Roads" shapefiles (public domain), one zip
per county. For each image in data/ we ask the Census geocoder which counties it touches, then
download those counties' zips into data/roads/. The zips are read as-is with pyshp (pip install pyshp).

Run from anywhere:  python scripts/roads.py [--dry-run]
"""
import argparse
import json

import numpy as np
import rasterio
import requests
import shapefile
from rasterio.warp import transform_bounds

from buildings import NUM_IMAGES, download
from dataset import DATA_DIR

YEAR = 2026
ROADS_DIR = DATA_DIR / "roads"
COUNTIES_JSON = ROADS_DIR / "image_counties.json"   # cache: image number -> county codes
URL = "https://www2.census.gov/geo/tiger/TIGER{year}/ROADS/tl_{year}_{fips}_roads.zip"
GEOCODER = "https://geocoding.geo.census.gov/geocoder/geographies/coordinates"
ROADS_CRS = "EPSG:4269"   # TIGER is in NAD83 lon/lat (within ~1 m of WGS84 lon/lat)

# MTFCC road type codes: https://www.census.gov/library/reference/code-lists/mt-feature-class-codes.html
ROAD_TYPES = {
    "S1100": "primary",       # highways with limited access
    "S1200": "secondary",     # main roads, US/state highways
    "S1400": "local",         # neighborhood streets, rural roads
    "S1500": "4wd trail",
    "S1630": "ramp",
    "S1640": "service",       # frontage / service drives
    "S1710": "walkway",
    "S1720": "stairway",
    "S1730": "alley",
    "S1740": "private",       # private roads, e.g. in subdivisions
    "S1750": "internal",      # Census internal use
    "S1780": "parking lot",
    "S1820": "bike path",
    "S1830": "bridle path",
}


def zip_path(fips):
    return ROADS_DIR / f"tl_{YEAR}_{fips}_roads.zip"


def county_at(lon, lat):
    """5-digit county code (state + county FIPS) of a point, from the Census geocoder."""
    params = {"x": lon, "y": lat, "benchmark": "Public_AR_Current", "vintage": "Current_Current",
              "layers": "Counties", "format": "json"}
    r = requests.get(GEOCODER, params=params, timeout=60)
    r.raise_for_status()
    counties = r.json()["result"]["geographies"]["Counties"]
    return counties[0]["GEOID"] if counties else None   # None = point is offshore


def image_counties(i):
    """Every county image i touches. Checks a 3x3 grid of points over the image (corners, edge
    middles, center); counties are much bigger than our images, so that's enough.
    Saved to data/roads/image_counties.json so the geocoder is only asked once per image."""
    cache = json.loads(COUNTIES_JSON.read_text()) if COUNTIES_JSON.exists() else {}
    if str(i) in cache:
        return cache[str(i)]

    with rasterio.open(DATA_DIR / f"image_{i}" / "image.tif") as src:
        west, south, east, north = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    codes = set()
    for lon in np.linspace(west, east, 3):
        for lat in np.linspace(south, north, 3):
            code = county_at(lon, lat)
            if code:
                codes.add(code)

    cache[str(i)] = sorted(codes)
    ROADS_DIR.mkdir(parents=True, exist_ok=True)
    COUNTIES_JSON.write_text(json.dumps(cache, indent=1))
    return cache[str(i)]


def ensure_files(fips_codes, dry_run=False):
    """Downloads the road zips for these counties that aren't in data/roads/ yet."""
    ROADS_DIR.mkdir(parents=True, exist_ok=True)
    for fips in fips_codes:
        path = zip_path(fips)
        if path.exists():
            continue
        url = URL.format(year=YEAR, fips=fips)
        if dry_run:
            print("would download", path.name)
        else:
            print("downloading", path.name)
            download(url, path)


def load_roads(fips_codes, lon_w, lat_s, lon_e, lat_n):
    """Roads in these counties whose bounding box overlaps the lon/lat box.

    Returns a list of dicts: name, mtfcc, type, and parts (a list of (N, 2) arrays of [lon, lat]).
    A road can have more than one part. Points are in ROADS_CRS (NAD83 lon/lat)."""
    ensure_files(fips_codes)
    roads = []
    for fips in fips_codes:
        reader = shapefile.Reader(str(zip_path(fips)))
        for sr in reader.iterShapeRecords(bbox=shapefile.BBox(lon_w, lat_s, lon_e, lat_n)):
            shape, rec = sr.shape, sr.record
            if shape is None or rec is None:
                continue
            points = np.array(shape.points)
            ends = list(shape.parts[1:]) + [len(points)]
            parts = [points[s:e] for s, e in zip(shape.parts, ends)]
            mtfcc = str(rec["MTFCC"])
            roads.append({
                "name": str(rec["FULLNAME"]),
                "mtfcc": mtfcc,
                "type": ROAD_TYPES.get(mtfcc, "other"),
                "parts": parts,
            })
        reader.close()
    return roads


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="list the files, don't download")
    args = parser.parse_args()

    needed = set()
    for i in range(1, NUM_IMAGES + 1):
        codes = image_counties(i)
        print(f"image_{i}: {codes}")
        needed |= set(codes)
    ensure_files(sorted(needed), args.dry_run)


if __name__ == "__main__":
    main()
