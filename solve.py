#!/usr/bin/env python3
"""
solve.py — Per-plot boundary correction using cross-correlation.

Key insight on confidence:
  - The global shift is reliable (proven on example truths)
  - Cross-correlation refinement is noisy — only trust it when:
      a) The peak is strong (high signal)
      b) The extra shift found is small (< 10m — big extra shifts are suspicious)
  - Confidence = how much we trust THIS specific plot's correction

Run:
    uv run solve.py data/34855_vaderbhairav_chandavad_nashik
"""

from __future__ import annotations

import statistics
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.windows import from_bounds
from scipy.signal import fftconvolve
from shapely.affinity import translate
from shapely.ops import transform as shp_transform
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).parent))
from bhume import load, score, write_predictions
from bhume.geo import geom_to_imagery_crs

warnings.filterwarnings("ignore")


# ── Parameters ────────────────────────────────────────────────────────────────

AREA_RATIO_LOW  = 0.5
AREA_RATIO_HIGH = 2.0
PAD_M = 60.0
MAX_EXTRA_SHIFT_M = 30.0

# Cross-correlation peak thresholds
PEAK_STRONG = 0.25   # very clear edge match
PEAK_MED    = 0.12   # moderate match
PEAK_WEAK   = 0.08   # barely any signal

# Extra shift sanity check — if cross-corr wants to move more than this ON TOP
# of the global shift, it's probably chasing noise
SUSPICIOUS_EXTRA_M = 12.0

# Confidence values — READ THIS CAREFULLY
# Global shift alone is actually good (IoU~0.71), so it gets medium-high conf.
# Cross-corr only INCREASES confidence when the signal is strong AND shift is small.
CONF_XCORR_STRONG_SMALL  = 0.88  # strong peak + small extra shift = very trustworthy
CONF_XCORR_STRONG_LARGE  = 0.55  # strong peak but big extra shift = uncertain
CONF_XCORR_MED           = 0.60  # medium peak, small shift = moderate trust
CONF_GLOBAL_GOOD_RATIO   = 0.65  # no cross-corr signal, but area ratio is fine
CONF_GLOBAL_OK_RATIO     = 0.50  # no cross-corr signal, area ratio somewhat off
CONF_NO_DATA             = 0.40  # no recorded area at all
CONF_FLAGGED             = None  # flagged plots get no confidence


# ── Helpers ───────────────────────────────────────────────────────────────────

def _utm_zone(geom) -> str:
    lon = geom.centroid.x
    return f"EPSG:{32600 + int((lon + 180) // 6) + 1}"


def area_ratio(row) -> float | None:
    m = row.get("map_area_sqm")
    r = row.get("recorded_area_sqm")
    if not m or not r or r == 0:
        return None
    return float(m) / float(r)


def compute_global_shift(village):
    utm = _utm_zone(village.example_truths.geometry.iloc[0])
    off_u = village.plots.to_crs(utm)
    tru_u = village.example_truths.to_crs(utm)
    dxs, dys = [], []
    for pn in village.example_truths.index:
        if pn in off_u.index:
            o = off_u.loc[pn, "geometry"].centroid
            t = tru_u.loc[pn, "geometry"].centroid
            dxs.append(t.x - o.x)
            dys.append(t.y - o.y)
    if not dxs:
        raise ValueError("No matching plots between truths and cadastre")
    return statistics.median(dxs), statistics.median(dys)


def render_outline_mask(geom_px, height: int, width: int) -> np.ndarray:
    from PIL import Image, ImageDraw
    img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(img)
    rings = []
    if geom_px.geom_type == "Polygon":
        rings.append(list(geom_px.exterior.coords))
    elif geom_px.geom_type == "MultiPolygon":
        for poly in geom_px.geoms:
            rings.append(list(poly.exterior.coords))
    for ring in rings:
        pts = [(float(x), float(y)) for x, y in ring]
        if len(pts) >= 2:
            draw.line(pts, fill=255, width=2)
    return np.array(img, dtype=np.float32) / 255.0


def geom_to_pixel_space(geom_mercator, raster_transform):
    tf = raster_transform
    def to_px(xs, ys, zs=None):
        cols = [(x - tf.c) / tf.a for x in xs]
        rows = [(y - tf.f) / tf.e for y in ys]
        return cols, rows
    return shp_transform(to_px, geom_mercator)


def get_boundary_crop(bnd_src, geom_4326, pad_m):
    geom_bnd = geom_to_imagery_crs(bnd_src, geom_4326)
    minx, miny, maxx, maxy = geom_bnd.bounds
    left, bottom, right, top = minx - pad_m, miny - pad_m, maxx + pad_m, maxy + pad_m
    dl, db, dr, dt = bnd_src.bounds
    left, bottom = max(left, dl), max(bottom, db)
    right, top   = min(right, dr), min(top, dt)
    if right <= left or top <= bottom:
        return None, None, None
    window = from_bounds(left, bottom, right, top, transform=bnd_src.transform)
    data = bnd_src.read(1, window=window).astype(np.float32)
    win_tf = bnd_src.window_transform(window)
    pixel_size_m = abs(bnd_src.transform.a)
    return data, win_tf, pixel_size_m


def cross_correlate_shift(boundary_crop, outline_mask, pixel_size_m, max_shift_m):
    bc = boundary_crop.copy()
    if bc.max() > 0:
        bc /= bc.max()
    om = outline_mask.copy()
    corr = fftconvolve(bc, om[::-1, ::-1], mode="full")
    max_px = int(max_shift_m / pixel_size_m)
    cy, cx = np.array(corr.shape) // 2
    y0, y1 = max(0, cy - max_px), min(corr.shape[0], cy + max_px + 1)
    x0, x1 = max(0, cx - max_px), min(corr.shape[1], cx + max_px + 1)
    search = corr[y0:y1, x0:x1]
    if search.size == 0:
        return 0.0, 0.0, 0.0
    peak_idx = np.unravel_index(np.argmax(search), search.shape)
    peak_val = float(search[peak_idx])
    total = float(om.sum())
    peak_score = peak_val / total if total > 0 else 0.0
    dy_px = (y0 + peak_idx[0]) - cy
    dx_px = (x0 + peak_idx[1]) - cx
    return dx_px * pixel_size_m, -dy_px * pixel_size_m, peak_score


# ── Main logic ────────────────────────────────────────────────────────────────

def make_predictions(village_dir: str):
    village = load(village_dir)
    print(f"Loaded: {village.slug}")
    print(f"  {len(village.plots)} plots · {len(village.example_truths)} example truths")

    if village.boundaries_path is None:
        raise FileNotFoundError("boundaries.tif not found")

    gdx, gdy = compute_global_shift(village)
    print(f"  Global shift: dx={gdx:.1f}m  dy={gdy:.1f}m")

    utm = _utm_zone(village.plots.geometry.iloc[0])
    plots_u = village.plots.to_crs(utm)

    rows = []
    stats = {"xcorr_strong": 0, "xcorr_med": 0, "global": 0, "flagged": 0}

    with rasterio.open(village.boundaries_path) as bnd_src:
        total = len(village.plots)
        for i, (pn, row) in enumerate(village.plots.iterrows()):
            if i % 200 == 0:
                print(f"  {i+1}/{total} plots processed...", end="\r")

            geom_orig = row["geometry"]
            geom_u    = plots_u.loc[pn, "geometry"]
            ratio     = area_ratio(row)

            # ── Flag bad area ratio ────────────────────────────────────────
            if ratio is not None and (ratio < AREA_RATIO_LOW or ratio > AREA_RATIO_HIGH):
                rows.append({
                    "plot_number": pn, "status": "flagged", "confidence": None,
                    "method_note": f"area_ratio={ratio:.2f} out of range — shape mismatch",
                    "geometry": geom_orig,
                })
                stats["flagged"] += 1
                continue

            # ── Try cross-correlation ──────────────────────────────────────
            dx_extra, dy_extra, peak_score = 0.0, 0.0, 0.0
            xcorr_ok = False
            try:
                geom_shifted_u = translate(geom_u, gdx, gdy)
                tmp = gpd.GeoDataFrame(geometry=[geom_shifted_u], crs=utm)
                geom_shifted_4326 = tmp.to_crs("EPSG:4326").geometry.iloc[0]

                bnd_crop, win_tf, px_size = get_boundary_crop(
                    bnd_src, geom_shifted_4326, PAD_M)
                if bnd_crop is not None and min(bnd_crop.shape) > 10:
                    H, W = bnd_crop.shape
                    geom_bnd = geom_to_imagery_crs(bnd_src, geom_shifted_4326)
                    geom_px  = geom_to_pixel_space(geom_bnd, win_tf)
                    outline  = render_outline_mask(geom_px, H, W)
                    if outline.sum() > 5:
                        dx_extra, dy_extra, peak_score = cross_correlate_shift(
                            bnd_crop, outline, px_size, MAX_EXTRA_SHIFT_M)
                        xcorr_ok = peak_score >= PEAK_WEAK
            except Exception:
                pass

            # ── Decide shift and confidence ────────────────────────────────
            extra_magnitude = (dx_extra**2 + dy_extra**2) ** 0.5  # metres

            if xcorr_ok and peak_score >= PEAK_STRONG and extra_magnitude <= SUSPICIOUS_EXTRA_M:
                # Strong clear signal, small refinement → very trustworthy
                final_dx, final_dy = gdx + dx_extra, gdy + dy_extra
                conf = CONF_XCORR_STRONG_SMALL
                note = (f"xcorr strong peak={peak_score:.3f} "
                        f"extra={extra_magnitude:.1f}m → high trust")
                stats["xcorr_strong"] += 1

            elif xcorr_ok and peak_score >= PEAK_STRONG:
                # Strong signal but large refinement → suspicious, lower confidence
                final_dx, final_dy = gdx + dx_extra, gdy + dy_extra
                conf = CONF_XCORR_STRONG_LARGE
                note = (f"xcorr strong but large extra={extra_magnitude:.1f}m "
                        f"peak={peak_score:.3f} → moderate trust")
                stats["xcorr_med"] += 1

            elif xcorr_ok and peak_score >= PEAK_MED and extra_magnitude <= SUSPICIOUS_EXTRA_M:
                # Medium signal, small refinement → moderate trust
                final_dx, final_dy = gdx + dx_extra, gdy + dy_extra
                conf = CONF_XCORR_MED
                note = (f"xcorr medium peak={peak_score:.3f} "
                        f"extra={extra_magnitude:.1f}m → moderate trust")
                stats["xcorr_med"] += 1

            else:
                # No good cross-corr signal → use global shift
                # Global shift is reliable so gets decent confidence
                final_dx, final_dy = gdx, gdy
                if ratio is None:
                    conf = CONF_NO_DATA
                    note = "global shift · no area data · no boundary signal"
                elif 0.8 <= ratio <= 1.25:
                    conf = CONF_GLOBAL_GOOD_RATIO
                    note = f"global shift · area_ratio={ratio:.2f} good"
                else:
                    conf = CONF_GLOBAL_OK_RATIO
                    note = f"global shift · area_ratio={ratio:.2f} acceptable"
                stats["global"] += 1

            shifted_u = translate(geom_u, final_dx, final_dy)
            tmp = gpd.GeoDataFrame(geometry=[shifted_u], crs=utm)
            shifted_4326 = tmp.to_crs("EPSG:4326").geometry.iloc[0]

            rows.append({
                "plot_number": pn, "status": "corrected",
                "confidence": round(conf, 3), "method_note": note,
                "geometry": shifted_4326,
            })

    print(f"\n  XCorr-strong={stats['xcorr_strong']}  "
          f"XCorr-med={stats['xcorr_med']}  "
          f"Global={stats['global']}  Flagged={stats['flagged']}")

    preds = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    preds = preds.set_index("plot_number", drop=False)
    return preds, village


def main(village_dir: str):
    preds, village = make_predictions(village_dir)
    out = Path(village_dir) / "predictions.geojson"
    write_predictions(out, preds)
    print(f"Saved → {out}")
    print()
    print(score(preds, village))


if __name__ == "__main__":
    vdir = sys.argv[1] if len(sys.argv) > 1 else "data/34855_vaderbhairav_chandavad_nashik"
    main(vdir)