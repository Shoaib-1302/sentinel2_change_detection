"""
Part 4: Visualisation

Produces three figures:
  1. RGB composites for both dates (side-by-side)
  2. Change maps — continuous (SAM) and binary — side-by-side
  3. Interactive Folium map with change polygons overlaid on a basemap
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import rasterio
import geopandas as gpd
import folium
from folium.plugins import MiniMap

PROCESSED_DIR = "data/processed"
OUTPUTS_DIR   = "outputs"
os.makedirs(OUTPUTS_DIR, exist_ok=True)

DATE_BEFORE = "sentinel2_20230812"
DATE_AFTER  = "sentinel2_20230902"
DATE_LABELS = {"sentinel2_20230812": "12 Aug 2023",
               "sentinel2_20230902": "02 Sep 2023"}


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_stack(date: str) -> tuple:
    path = os.path.join(PROCESSED_DIR, f"{date}_stack.tif")
    with rasterio.open(path) as src:
        data    = src.read().astype(np.float32)   # (3, H, W)  B02,B03,B04
        profile = src.profile
        bounds  = src.bounds
        crs     = src.crs
    return np.transpose(data, (1, 2, 0)), profile, bounds, crs


def normalise_rgb(stack: np.ndarray, p_lo: float = 2, p_hi: float = 98) -> np.ndarray:
    """Percentile stretch → [0, 1].  Input is (H, W, 3) order B02,B03,B04."""
    # Sentinel-2 RGB is B04 (R), B03 (G), B02 (B)
    rgb = stack[:, :, [2, 1, 0]].copy()   # reorder to R,G,B
    out = np.zeros_like(rgb, dtype=np.float32)
    for c in range(3):
        lo = np.percentile(rgb[:, :, c], p_lo)
        hi = np.percentile(rgb[:, :, c], p_hi)
        out[:, :, c] = np.clip((rgb[:, :, c] - lo) / (hi - lo + 1e-6), 0, 1)
    return out


def load_change_maps() -> tuple:
    def _r(name):
        with rasterio.open(os.path.join(PROCESSED_DIR, name)) as src:
            return src.read(1), src.profile
    return _r("change_map.tif"), _r("change_binary.tif")


# ── Figure 1: RGB composites ──────────────────────────────────────────────────

def plot_rgb_composites():
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), constrained_layout=True)
    fig.suptitle("Sentinel-2 True-Colour Composites (B04/B03/B02)",
                 fontsize=14, fontweight="bold")

    for ax, date in zip(axes, [DATE_BEFORE, DATE_AFTER]):
        stack, _, bounds, _ = load_stack(date)
        rgb = normalise_rgb(stack)
        ax.imshow(rgb, interpolation="bilinear")
        ax.set_title(DATE_LABELS[date], fontsize=12)
        ax.axis("off")

    out = os.path.join(OUTPUTS_DIR, "fig1_rgb_composites.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")
    return out


# ── Figure 2: Change maps ─────────────────────────────────────────────────────

def plot_change_maps():
    (cmap_data, _), (binary_data, _) = load_change_maps()

    # Custom diverging-ish colormap: low change = dark blue → high = bright red
    cmap_continuous = LinearSegmentedColormap.from_list(
        "change", ["#0d0221", "#1a237e", "#ffd600", "#ff3d00"], N=256)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), constrained_layout=True)
    fig.suptitle("Change Detection Results (Aug → Sep 2023, Spectral Angle Mapper)",
                 fontsize=14, fontweight="bold")

    # Continuous map
    im = axes[0].imshow(cmap_data, cmap=cmap_continuous, vmin=0, vmax=1,
                        interpolation="bilinear")
    axes[0].set_title("Continuous Change Map (SAM score)", fontsize=12)
    axes[0].axis("off")
    plt.colorbar(im, ax=axes[0], fraction=0.03, pad=0.02,
                 label="Normalised spectral angle (0 = no change, 1 = max change)")

    # Binary map
    axes[1].imshow(binary_data, cmap="RdYlGn_r", vmin=0, vmax=1,
                   interpolation="nearest")
    axes[1].set_title("Binary Change Map (top 10% threshold)", fontsize=12)
    axes[1].axis("off")
    no_chg = mpatches.Patch(color="#1a9850", label="No change")
    chg    = mpatches.Patch(color="#d73027", label="Changed")
    axes[1].legend(handles=[no_chg, chg], loc="lower right", fontsize=10)

    out = os.path.join(OUTPUTS_DIR, "fig2_change_maps.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")
    return out


# ── Figure 3: Interactive Folium map ──────────────────────────────────────────

def make_folium_map():
    geojson_path = os.path.join(PROCESSED_DIR, "change_features.geojson")
    gdf = gpd.read_file(geojson_path)

    # Centre map on the centroid of all features
    centroid = gdf.geometry.unary_union.centroid
    m = folium.Map(
        location=[centroid.y, centroid.x],
        zoom_start=13,
        tiles="CartoDB positron",
    )

    # Satellite basemap layer
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Satellite",
        overlay=False,
    ).add_to(m)

    # Style function: colour by confidence
    def style_fn(feature):
        conf = feature["properties"].get("confidence", 0)
        # Red gradient: low confidence = yellow, high = dark red
        r = int(200 + 55 * conf)
        g = int(200 * (1 - conf))
        b = 50
        colour = f"#{r:02x}{g:02x}{b:02x}"
        return {
            "fillColor": colour,
            "color":     "#333333",
            "weight":    0.5,
            "fillOpacity": 0.65,
        }

    # Add change polygons
    folium.GeoJson(
        gdf.__geo_interface__,
        name="Change Features",
        style_function=style_fn,
        tooltip=folium.GeoJsonTooltip(
            fields=["area_m2", "confidence"],
            aliases=["Area (m²)", "Confidence"],
            localize=True,
        ),
    ).add_to(m)

    # Mini-map + layer control
    MiniMap(toggle_display=True).add_to(m)
    folium.LayerControl().add_to(m)

    # Legend
    legend_html = """
    <div style="position: fixed; bottom: 30px; left: 30px; z-index: 1000;
                background-color: white; padding: 12px 16px; border-radius: 8px;
                border: 1px solid #ccc; font-size: 13px; line-height: 1.8;">
      <b>Change Features (Aug→Sep 2023)</b><br>
      <span style="background:#ffdc32;width:14px;height:14px;display:inline-block;border:1px solid #555;"></span>
        Low confidence<br>
      <span style="background:#c80032;width:14px;height:14px;display:inline-block;border:1px solid #555;"></span>
        High confidence<br>
      <i>Method: Spectral Angle Mapper (SAM)</i>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    out = os.path.join(OUTPUTS_DIR, "fig3_interactive_map.html")
    m.save(out)
    print(f"  Saved: {out}")
    return out


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("PART 4: Visualisation")
    print("=" * 60)

    print("\n[Fig 1] RGB composites...")
    plot_rgb_composites()

    print("[Fig 2] Change maps...")
    plot_change_maps()

    print("[Fig 3] Interactive Folium map...")
    make_folium_map()

    print("\n" + "=" * 60)
    print("Part 4 complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
