"""
Part 2: Change Detection
Implements two methods:
  1. Euclidean distance (from example_change_detection.py) as baseline
  2. Spectral Angle Mapper (SAM) — our primary method

Both produce a continuous change map and a binary change map.
The SAM method is more robust to illumination/atmospheric differences.
"""

import os
import numpy as np
import rasterio
from rasterio.enums import Resampling
from scipy.ndimage import gaussian_filter

PROCESSED_DIR = "data/processed"
os.makedirs(PROCESSED_DIR, exist_ok=True)

DATE_BEFORE = "sentinel2_20230812"
DATE_AFTER  = "sentinel2_20230902"


# ── Baseline method from example_change_detection.py ──────────────────────────

def compute_change_distance(image_before: np.ndarray,
                            image_after:  np.ndarray):
    """
    Euclidean distance in multi-band feature space.
    (From the provided example script.)
    """
    image_before = image_before.astype(np.float32)
    image_after  = image_after.astype(np.float32)

    difference = image_after - image_before
    distance   = np.linalg.norm(difference, axis=2)  # (H, W)

    min_val, max_val = distance.min(), distance.max()
    if max_val - min_val == 0:
        change_probability = np.zeros_like(distance, dtype=np.float32)
    else:
        change_probability = (distance - min_val) / (max_val - min_val)

    change_uint8 = (change_probability * 255).astype(np.uint8)
    return change_uint8, change_probability


# ── Primary method: Spectral Angle Mapper (SAM) ────────────────────────────────

def compute_spectral_angle(image_before: np.ndarray,
                           image_after:  np.ndarray) -> np.ndarray:
    """
    Spectral Angle Mapper (SAM).

    Computes the angle (in radians) between the spectral vectors of
    corresponding pixels across the two dates. A larger angle indicates
    greater spectral change and is less sensitive to brightness/illumination
    differences than simple differencing.

    Parameters
    ----------
    image_before, image_after : np.ndarray, shape (H, W, bands)

    Returns
    -------
    angle : np.ndarray, shape (H, W), values in [0, π]
    """
    b = image_before.astype(np.float32)
    a = image_after.astype(np.float32)

    # Dot product across band axis
    dot = np.sum(b * a, axis=2)

    # Norms
    norm_b = np.linalg.norm(b, axis=2)
    norm_a = np.linalg.norm(a, axis=2)

    # Cosine similarity; clip to avoid arccos domain errors
    denom = norm_b * norm_a
    # Where both pixels are zero (no data), angle is 0
    valid = denom > 0
    cos_angle = np.where(valid, dot / np.clip(denom, 1e-10, None), 1.0)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)

    return np.arccos(cos_angle).astype(np.float32)


def sam_change_detection(image_before: np.ndarray,
                         image_after:  np.ndarray,
                         smooth_sigma: float = 1.5,
                         threshold_percentile: float = 90.0):
    """
    SAM-based change detection with optional spatial smoothing and
    percentile-based thresholding.

    Returns
    -------
    change_map     : float32 [0, 1] normalised change probability
    change_binary  : uint8  binary mask (1 = changed, 0 = no change)
    threshold_val  : float  threshold applied (in radians)
    """
    angle = compute_spectral_angle(image_before, image_after)

    # Smooth to reduce salt-and-pepper noise
    angle_smooth = gaussian_filter(angle, sigma=smooth_sigma)

    # Normalise to [0, 1]
    lo, hi = angle_smooth.min(), angle_smooth.max()
    change_map = ((angle_smooth - lo) / (hi - lo + 1e-10)).astype(np.float32)

    # Binary threshold — mark top-N% as "changed"
    threshold_val = np.percentile(angle_smooth, threshold_percentile)
    change_binary = (angle_smooth >= threshold_val).astype(np.uint8)

    return change_map, change_binary, threshold_val


# ── I/O helpers ───────────────────────────────────────────────────────────────

def load_stack(date: str):
    """Load a 3-band stack as (H, W, 3) float array and return (array, profile)."""
    path = os.path.join(PROCESSED_DIR, f"{date}_stack.tif")
    with rasterio.open(path) as src:
        data = src.read().astype(np.float32)   # (3, H, W)
        profile = src.profile
    return np.transpose(data, (1, 2, 0)), profile  # → (H, W, 3)


def save_raster(array: np.ndarray, profile: dict,
                filename: str, dtype=None, nodata=None) -> str:
    """Write a 2-D array as a single-band GeoTIFF."""
    out_profile = profile.copy()
    arr = array if array.ndim == 2 else array
    out_profile.update(
        count=1,
        dtype=dtype or str(array.dtype),
        compress="lzw",
        driver="GTiff",
    )
    if nodata is not None:
        out_profile["nodata"] = nodata

    path = os.path.join(PROCESSED_DIR, filename)
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(arr, 1)
    return path


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("PART 2: Change Detection")
    print("=" * 60)

    print("\nLoading multi-band stacks...")
    img_before, profile = load_stack(DATE_BEFORE)
    img_after,  _        = load_stack(DATE_AFTER)
    print(f"  Stack shape: {img_before.shape}  dtype: {img_before.dtype}")

    # ── Method 1: Euclidean Distance (baseline) ────────────────────────
    print("\n[Method 1] Euclidean Distance (baseline from example script)...")
    eucl_uint8, eucl_prob = compute_change_distance(img_before, img_after)

    threshold_eucl = np.percentile(eucl_prob, 90)
    binary_eucl = (eucl_prob >= threshold_eucl).astype(np.uint8)

    p1 = save_raster(eucl_prob,   profile, "change_map_euclidean.tif",   dtype="float32")
    p2 = save_raster(binary_eucl, profile, "change_binary_euclidean.tif", dtype="uint8", nodata=255)
    print(f"  Saved: {p1}")
    print(f"  Saved: {p2}")
    print(f"  Changed pixels: {binary_eucl.sum():,}  "
          f"({100 * binary_eucl.mean():.1f}% of AOI)")

    # ── Method 2: Spectral Angle Mapper (primary) ─────────────────────
    print("\n[Method 2] Spectral Angle Mapper (primary method)...")
    sam_map, sam_binary, sam_thresh = sam_change_detection(
        img_before, img_after,
        smooth_sigma=1.5,
        threshold_percentile=90.0
    )

    p3 = save_raster(sam_map,    profile, "change_map.tif",    dtype="float32")
    p4 = save_raster(sam_binary, profile, "change_binary.tif", dtype="uint8", nodata=255)
    print(f"  Saved: {p3}")
    print(f"  Saved: {p4}")
    print(f"  SAM angle threshold: {np.degrees(sam_thresh):.2f}°")
    print(f"  Changed pixels: {sam_binary.sum():,}  "
          f"({100 * sam_binary.mean():.1f}% of AOI)")

    print("\n" + "=" * 60)
    print("Part 2 complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
