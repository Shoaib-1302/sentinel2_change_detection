"""
Part 1: Data Preparation
Load Sentinel-2 bands (B02, B03, B04) for both dates,
verify metadata consistency, and stack into multi-band GeoTIFFs.
"""

# pyright: reportMissingImports=false

import os
import rasterio  # type: ignore[import-not-found]
import numpy as np
from rasterio.enums import Resampling

DATA_DIR = "data"
PROCESSED_DIR = "data/processed"
os.makedirs(PROCESSED_DIR, exist_ok=True)

DATES = ["sentinel2_20230812", "sentinel2_20230902"]
BANDS = ["B02", "B03", "B04"]
BAND_NAMES = {"B02": "Blue", "B03": "Green", "B04": "Red"}


def load_band(path: str) -> tuple:
    """Load a single band raster and return (data, profile)."""
    with rasterio.open(path) as src:
        data = src.read(1)
        profile = src.profile
        crs = src.crs
        transform = src.transform
        shape = src.shape
    return data, profile, crs, transform, shape


def verify_consistency(meta_list: list, date: str) -> None:
    """Verify all bands share the same CRS, transform, and shape."""
    crs_set = set(str(m["crs"]) for m in meta_list)
    transform_set = set(str(m["transform"]) for m in meta_list)
    shape_set = set(m["shape"] for m in meta_list)

    assert len(crs_set) == 1, f"[{date}] CRS mismatch across bands: {crs_set}"
    assert len(transform_set) == 1, f"[{date}] Transform mismatch across bands: {transform_set}"
    assert len(shape_set) == 1, f"[{date}] Shape mismatch across bands: {shape_set}"

    print(f"  ✓ CRS:       {list(crs_set)[0]}")
    print(f"  ✓ Transform: {list(transform_set)[0]}")
    print(f"  ✓ Shape:     {list(shape_set)[0]}")


def stack_bands(date: str) -> str:
    """Load all 3 bands for a date, verify, and write a 3-band stack."""
    folder = os.path.join(DATA_DIR, date)
    print(f"\n[{date}] Loading bands...")

    arrays = []
    metas = []

    for band_file in BANDS:
        path = os.path.join(folder, f"{band_file}.tif")
        data, profile, crs, transform, shape = load_band(path)
        arrays.append(data)
        metas.append({"crs": crs, "transform": transform, "shape": shape})
        print(f"  Loaded {band_file} ({BAND_NAMES[band_file]}): shape={shape}, dtype={data.dtype}, "
              f"min={data.min()}, max={data.max()}")

    print(f"\n[{date}] Verifying metadata consistency...")
    verify_consistency(metas, date)

    # Stack into (bands, height, width)
    stack = np.stack(arrays, axis=0)

    # Build output profile
    out_profile = profile.copy()
    out_profile.update(
        count=3,
        dtype=rasterio.uint16,
        compress="lzw",
        driver="GTiff"
    )

    out_path = os.path.join(PROCESSED_DIR, f"{date}_stack.tif")
    with rasterio.open(out_path, "w", **out_profile) as dst:
        dst.write(stack)
        dst.update_tags(
            date=date,
            bands="B02_Blue,B03_Green,B04_Red",
            source="Sentinel-2"
        )

    print(f"\n  ✓ Stack saved: {out_path}  (shape={stack.shape})")
    return out_path


def main():
    print("=" * 60)
    print("PART 1: Data Preparation")
    print("=" * 60)

    stacks = {}
    for date in DATES:
        out_path = stack_bands(date)
        stacks[date] = out_path

    print("\n" + "=" * 60)
    print("Summary:")
    for date, path in stacks.items():
        with rasterio.open(path) as src:
            print(f"  {path}")
            print(f"    Bands:     {src.count}")
            print(f"    Shape:     {src.shape}")
            print(f"    CRS:       {src.crs}")
            print(f"    Transform: {src.transform}")
    print("=" * 60)
    print("\nPart 1 complete.\n")


if __name__ == "__main__":
    main()
