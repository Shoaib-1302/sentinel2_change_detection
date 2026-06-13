"""
Part 3: Change Feature Extraction and Storage

Converts the binary change raster into vector polygons and
stores them in a SQLite + SpatiaLite-compatible database.

Even without the SpatiaLite extension installed, geometries
are stored as WKT (Well-Known Text) so they remain fully
query-able and portable.
"""

import os
import sqlite3
import json
from datetime import datetime

import numpy as np
import rasterio
from rasterio.features import shapes as rasterio_shapes
import geopandas as gpd
from shapely.geometry import shape, mapping
from shapely.ops import unary_union

PROCESSED_DIR = "data/processed"
DB_PATH       = "data/change_features.db"

DATE_BEFORE = "20230812"
DATE_AFTER  = "20230902"

# Minimum area (m²) — filter tiny speckle polygons
MIN_AREA_M2 = 500.0


def raster_to_polygons(binary_tif: str, min_area_m2: float = MIN_AREA_M2) -> gpd.GeoDataFrame:
    """
    Vectorise a binary raster into a GeoDataFrame of change polygons.

    Uses rasterio.features.shapes to trace connected regions of 1-pixels,
    reprojects to EPSG:4326, and filters out sub-minimal patches.
    """
    with rasterio.open(binary_tif) as src:
        data      = src.read(1).astype(np.uint8)
        transform = src.transform
        crs       = src.crs

    # Extract shapes only for changed pixels (value == 1)
    mask       = (data == 1)
    raw_shapes = list(rasterio_shapes(data, mask=mask, transform=transform))

    if not raw_shapes:
        print("  Warning: no change polygons found in binary raster.")
        return gpd.GeoDataFrame(columns=["geometry", "area_m2", "confidence"])

    geoms      = [shape(geom) for geom, val in raw_shapes if val == 1]
    gdf        = gpd.GeoDataFrame(geometry=geoms, crs=crs)

    # Compute area in native CRS (UTM metres²)
    gdf["area_m2"] = gdf.geometry.area

    # Filter tiny patches
    gdf = gdf[gdf["area_m2"] >= min_area_m2].copy()
    print(f"  Polygons after area filter (>= {min_area_m2} m²): {len(gdf)}")

    # Assign a confidence score (normalised log-area – higher area → higher confidence)
    log_area = np.log1p(gdf["area_m2"])
    gdf["confidence"] = ((log_area - log_area.min()) /
                         (log_area.max() - log_area.min() + 1e-10)).round(4)

    # Reproject to EPSG:4326 for interoperability
    gdf = gdf.to_crs(epsg=4326)

    return gdf.reset_index(drop=True)


def create_database(db_path: str) -> sqlite3.Connection:
    """Create (or re-create) the SQLite database with the change_features table."""
    if os.path.exists(db_path):
        os.remove(db_path)

    conn = sqlite3.connect(db_path)
    cur  = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS change_features (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            date_before TEXT    NOT NULL,
            date_after  TEXT    NOT NULL,
            area_m2     REAL    NOT NULL,
            confidence  REAL    NOT NULL,
            geometry    TEXT    NOT NULL   -- WKT (EPSG:4326)
        )
    """)

    # Metadata table for pipeline provenance
    cur.execute("""
        CREATE TABLE IF NOT EXISTS pipeline_metadata (
            key   TEXT PRIMARY KEY,
            value TEXT
        )
    """)

    conn.commit()
    return conn


def insert_features(conn: sqlite3.Connection,
                    gdf: gpd.GeoDataFrame,
                    date_before: str,
                    date_after:  str) -> int:
    """Insert GeoDataFrame rows into change_features table as WKT."""
    cur    = conn.cursor()
    rows   = []
    for _, row in gdf.iterrows():
        rows.append((
            date_before,
            date_after,
            float(row["area_m2"]),
            float(row["confidence"]),
            row["geometry"].wkt,
        ))

    cur.executemany("""
        INSERT INTO change_features
            (date_before, date_after, area_m2, confidence, geometry)
        VALUES (?, ?, ?, ?, ?)
    """, rows)
    conn.commit()
    return len(rows)


def insert_metadata(conn: sqlite3.Connection, gdf: gpd.GeoDataFrame,
                    date_before: str, date_after: str) -> None:
    cur = conn.cursor()
    meta = {
        "pipeline_run": datetime.utcnow().isoformat(),
        "date_before":  date_before,
        "date_after":   date_after,
        "crs":          "EPSG:4326",
        "total_features": str(len(gdf)),
        "total_area_m2":  str(round(gdf["area_m2"].sum(), 2)),
        "min_area_filter_m2": str(MIN_AREA_M2),
        "method": "Spectral Angle Mapper (SAM), sigma=1.5, threshold=90th percentile",
    }
    cur.executemany(
        "INSERT OR REPLACE INTO pipeline_metadata (key, value) VALUES (?, ?)",
        list(meta.items())
    )
    conn.commit()


def export_geojson(gdf: gpd.GeoDataFrame, path: str) -> None:
    """Also export the features as GeoJSON for easy viewing."""
    gdf[["geometry", "area_m2", "confidence"]].to_file(path, driver="GeoJSON")
    print(f"  GeoJSON exported: {path}")


def main():
    print("=" * 60)
    print("PART 3: Feature Extraction & Storage")
    print("=" * 60)

    binary_tif = os.path.join(PROCESSED_DIR, "change_binary.tif")

    print(f"\nVectorising binary change raster: {binary_tif}")
    gdf = raster_to_polygons(binary_tif)

    if gdf.empty:
        print("No features to store. Exiting.")
        return

    print(f"\nSummary of extracted features:")
    print(f"  Total polygons:  {len(gdf)}")
    print(f"  Total area:      {gdf['area_m2'].sum():,.0f} m²  "
          f"({gdf['area_m2'].sum()/1e6:.2f} km²)")
    print(f"  Largest patch:   {gdf['area_m2'].max():,.0f} m²")
    print(f"  Median patch:    {gdf['area_m2'].median():,.0f} m²")

    print(f"\nCreating SQLite database: {DB_PATH}")
    conn = create_database(DB_PATH)

    n = insert_features(conn, gdf, DATE_BEFORE, DATE_AFTER)
    insert_metadata(conn, gdf, DATE_BEFORE, DATE_AFTER)
    print(f"  Inserted {n} features into change_features table.")

    # Verify with a query
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*), AVG(area_m2), SUM(area_m2) FROM change_features")
    count, avg_area, total_area = cur.fetchone()
    print(f"\n  DB verification:")
    print(f"    Rows:        {count}")
    print(f"    Avg area:    {avg_area:,.1f} m²")
    print(f"    Total area:  {total_area:,.1f} m²")

    # Also export GeoJSON
    geojson_path = os.path.join(PROCESSED_DIR, "change_features.geojson")
    export_geojson(gdf, geojson_path)

    conn.close()
    print("\n" + "=" * 60)
    print("Part 3 complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
