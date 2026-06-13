# Sentinel-2 Change Detection — Technical Assignment

## Overview

This repository implements a four-part pipeline that detects land-surface changes between two Sentinel-2 acquisitions over the same area of interest (AOI):

| Date | Folder |
|------|--------|
| Before | `data/sentinel2_20230812/` |
| After  | `data/sentinel2_20230902/` |

Bands used: **B02** (Blue), **B03** (Green), **B04** (Red)

---

## Repository Structure

```
.
├── data/
│   ├── sentinel2_20230812/          # Raw input (B02, B03, B04)
│   ├── sentinel2_20230902/          # Raw input (B02, B03, B04)
│   ├── processed/                   # Intermediate & output rasters
│   │   ├── sentinel2_20230812_stack.tif
│   │   ├── sentinel2_20230902_stack.tif
│   │   ├── change_map.tif           # Continuous SAM change score [0,1]
│   │   ├── change_binary.tif        # Binary change mask
│   │   ├── change_map_euclidean.tif # Baseline method (for comparison)
│   │   ├── change_binary_euclidean.tif
│   │   └── change_features.geojson  # Vectorised change polygons
│   └── change_features.db           # SQLite database of change features
├── outputs/
│   ├── fig1_rgb_composites.png      # True-colour images for both dates
│   ├── fig2_change_maps.png         # Continuous + binary change maps
│   └── fig3_interactive_map.html    # Interactive Folium map
├── aoi.geojson
├── example_change_detection.py      # Provided baseline script
├── part1_data_preparation.py
├── part2_change_detection.py
├── part3_feature_extraction.py
├── part4_visualisation.py
├── run_pipeline.py                  # Master runner
└── README.md
```

---

## Setup

```bash
pip install rasterio geopandas shapely numpy matplotlib scipy scikit-image folium fiona pyproj
```

Python 3.9+ required.

On Windows PowerShell, create and activate the virtual environment with:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, run this once in the same session first:

```powershell
Set-ExecutionPolicy -Scope Process RemoteSigned
```

---

## Running the Pipeline

Run all four parts at once:

```bash
python run_pipeline.py
```

Or run each part individually:

```bash
python part1_data_preparation.py
python part2_change_detection.py
python part3_feature_extraction.py
python part4_visualisation.py
```

---

## Methodology

### Part 1 — Data Preparation
- Loads each of the 3 Sentinel-2 bands per date using `rasterio`
- Verifies metadata consistency (CRS, affine transform, pixel shape) across bands
- Writes a co-registered 3-band GeoTIFF stack per date

### Part 2 — Change Detection

Two methods are implemented:

**Method A — Euclidean Distance (baseline)**  
Directly adapted from the provided `example_change_detection.py`. Computes the L2 norm of the per-pixel band difference vector. Simple and fast but sensitive to illumination and atmospheric differences between dates.

**Method B — Spectral Angle Mapper (SAM) [primary]**  
Computes the angle between the spectral vectors of corresponding pixels:

```
θ = arccos( (v_before · v_after) / (||v_before|| × ||v_after||) )
```

A larger angle indicates greater spectral change. SAM is inherently normalised by pixel brightness, making it more robust to seasonal illumination shifts and thin haze differences present between the two acquisition dates.

Post-processing:
- Gaussian smoothing (σ = 1.5) to suppress salt-and-pepper noise
- Binary thresholding at the **90th percentile** of spectral angle values

**Results:**
- Changed area: ~26.6 km² (10% of the tile)
- 1,867 change polygons (after filtering patches < 500 m²)

### Part 3 — Feature Extraction & Storage
- Vectorises the binary change raster using `rasterio.features.shapes`
- Filters polygons smaller than 500 m²
- Computes a **confidence score** (normalised log-area: larger contiguous patches = higher confidence)
- Reprojects to EPSG:4326
- Stores in a **SQLite database** (`change_features` table) with WKT geometry
- Also exports a GeoJSON for easy inspection

**Database schema:**
```sql
CREATE TABLE change_features (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    date_before TEXT,
    date_after  TEXT,
    area_m2     REAL,
    confidence  REAL,
    geometry    TEXT   -- WKT, EPSG:4326
);
```

### Part 4 — Visualisation
- **Figure 1** — True-colour RGB composites for both dates (2% percentile stretch)
- **Figure 2** — Continuous SAM change map + binary change mask
- **Figure 3** — Interactive Folium HTML map with polygon tooltips, satellite basemap, and confidence-based colour coding

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| SAM over pixel differencing | More robust to illumination & atmospheric variation between dates |
| 90th percentile threshold | Data-driven; avoids hardcoding an absolute reflectance value |
| 500 m² minimum patch filter | Removes sub-pixel noise artefacts while preserving real small changes |
| WKT geometry in SQLite | No SpatiaLite extension required; fully portable |
| Confidence = log-normalised area | Larger contiguous patches are more likely to be real landscape change |
