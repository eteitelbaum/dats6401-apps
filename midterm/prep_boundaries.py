"""Build light 2011 Census boundaries, with population, for the midterm's Leaflet (folium) map.

Run from the repo root:
    .venv/bin/python midterm/prep_boundaries.py

Reads (SHRUG 2.2, CC BY-NC-SA 4.0; cite Asher, Lunt, Matsuura and Novosad 2021 and the
Census of India 2011; see ~/Documents/shrug-api/data/CITATIONS.bib):
    shrug-pc11dist-poly-parquet/district.parquet     2011 district polygons, with names
    shrug-pc11state-poly-parquet/state.parquet       2011 state polygons, with names
    shrug-pca11-parquet/pc11_pca_clean_pc11dist.parquet   2011 Primary Census Abstract by district

Writes (derived from SHRUG, so CC BY-NC-SA 4.0):
    midterm/data/districts_2011.geojson   one polygon per 2011 district, with population
    midterm/data/states_2011.geojson      one polygon per 2011 state, for outlines; dissolved from
                                          the simplified districts so outlines sit on district borders

Steps:
    1. Snap vertices to a 0.0005-degree grid (about 50 m), so neighbors share borders exactly.
    2. Simplify with simplify_coverage, which simplifies shared borders together, so
       neighbors keep meeting with no gaps or overlaps.
    3. Join population on pc11_state_id + pc11_district_id (text, so "001" keeps its zeros).
    4. Round coordinates to 3 decimals (about 110 m) to shrink the file.

The files are light because of steps 2 and 4, not because they are GeoJSON: for the same
shapes, GeoJSON is larger than GeoPackage. Leaflet reads GeoJSON directly, so the web
files use it.

GeoJSON stores coordinates as [longitude, latitude]; folium markers take [latitude, longitude].
"""

from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely

SHRUG = Path.home() / "Documents/shrug-api/data/processed"
DISTRICTS = SHRUG / "shrug-pc11dist-poly-parquet/district.parquet"
STATES = SHRUG / "shrug-pc11state-poly-parquet/state.parquet"
PCA = SHRUG / "shrug-pca11-parquet/pc11_pca_clean_pc11dist.parquet"
OUT = Path(__file__).resolve().parent / "data"

SNAP_GRID = 0.0005   # degrees, about 50 m
TOLERANCE = 0.02     # degrees, about 2 km: district shapes stay recognizable at state zoom
DECIMALS = 3
KEYS = ["pc11_state_id", "pc11_district_id"]
PCA_COLS = {"pc11_pca_tot_p": "population", "pc11_pca_p_st": "pop_st", "pc11_pca_p_sc": "pop_sc"}

# The one SHRUG district with no name or population: the part of Jammu and Kashmir
# the 2011 Census did not cover. Kept so the map has no hole; shown as no data.
UNCOVERED = ("01", "000")
UNCOVERED_NAME = "Not covered by 2011 Census"


def lighten(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Snap, simplify as a coverage, and round coordinates."""
    gdf = gdf.copy()
    gdf["geometry"] = shapely.set_precision(gdf.geometry.values, SNAP_GRID)
    gdf["geometry"] = gdf.geometry.simplify_coverage(TOLERANCE)
    gdf["geometry"] = shapely.set_precision(gdf.geometry.values, 10 ** -DECIMALS)
    return gdf


def write(gdf: gpd.GeoDataFrame, name: str) -> None:
    path = OUT / name
    gdf.to_file(path, driver="GeoJSON", COORDINATE_PRECISION=DECIMALS)
    vertices = shapely.get_num_coordinates(gdf.geometry.values).sum()
    print(f"wrote {name}: {len(gdf)} features, {vertices:,} vertices, "
          f"{path.stat().st_size / 1e6:.1f} MB, {(~gdf.is_valid).sum()} invalid")


def main() -> None:
    OUT.mkdir(exist_ok=True)

    districts = gpd.read_parquet(DISTRICTS)
    raw_vertices = shapely.get_num_coordinates(districts.geometry.values).sum()
    print(f"{len(districts)} districts, {raw_vertices:,} vertices, EPSG:{districts.crs.to_epsg()}")
    uncovered = (districts["pc11_state_id"] == UNCOVERED[0]) & (districts["pc11_district_id"] == UNCOVERED[1])
    districts.loc[uncovered, "district_name"] = UNCOVERED_NAME

    pca = pd.read_parquet(PCA, columns=KEYS + list(PCA_COLS)).rename(columns=PCA_COLS)
    districts = districts.merge(pca, on=KEYS, how="left", indicator=True)
    no_pop = districts[districts["_merge"] == "left_only"]
    print(f"{len(no_pop)} district polygons with no population: "
          f"{no_pop[KEYS + ['district_name']].to_dict('records')}")
    no_poly = set(map(tuple, pca[KEYS].values)) - set(map(tuple, districts[KEYS].values))
    print(f"{len(no_poly)} population rows with no polygon: {sorted(no_poly)}")
    districts = districts.drop(columns="_merge")

    light = lighten(districts)
    cols = KEYS + ["district_name", *PCA_COLS.values(), "geometry"]
    write(light[cols], "districts_2011.geojson")

    names = pd.read_parquet(STATES, columns=["pc11_state_id", "state_name"])
    states = light.dissolve(by="pc11_state_id", as_index=False)[["pc11_state_id", "geometry"]]
    states = states.merge(names, on="pc11_state_id", how="left")
    print(f"{states['state_name'].isna().sum()} states with no name")
    write(states[["pc11_state_id", "state_name", "geometry"]], "states_2011.geojson")


if __name__ == "__main__":
    main()
