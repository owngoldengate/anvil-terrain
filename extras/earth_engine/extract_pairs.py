#!/usr/bin/env python3
"""
Anvil Terrain: Sentinel-2 before/after pair extraction for one fire.

STATUS: DRAFT. Written 2026-11-20 by Claude. Not yet run against Earth Engine.
Nothing this script produces counts as "verified" until a person has inspected
the export (see VERIFICATION_CHECKS below) and set the manifest status.

What it does
------------
1. Finds the fire in MTBS burned-area boundaries (name + year + state).
2. Builds one fixed 10 m grid (a UTM CRS and snapped transform) over the
   perimeter plus a buffer, so the export includes nearby unburned controls.
3. Builds pre-fire and post-fire Sentinel-2 surface-reflectance composites,
   masking clouds and shadows (Cloud Score+ cs_cdf) and cloud, shadow,
   snow and defective pixels (SCL band).
4. Records every contributing scene ID and date, and the clear-pixel
   coverage inside and outside the perimeter, in a local JSON manifest.
5. Optionally exports a single stacked GeoTIFF to Google Drive containing
   pre bands, post bands, per-window valid masks, clear-observation counts
   and a perimeter mask, all on the identical grid.

Free-only by design: Earth Engine noncommercial use plus Google Drive export.
There is no Cloud Storage or other paid export path.

Usage
-----
    pip install earthengine-api
    earthengine authenticate
    python extract_pairs.py configs/pine_gulch_2020.json --validate-only   # no Earth Engine needed
    python extract_pairs.py configs/pine_gulch_2020.json                   # dry run: manifest only
    python extract_pairs.py configs/pine_gulch_2020.json --export          # also submit the Drive export
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import sys
from pathlib import Path

SCRIPT_VERSION = "0.1.0-draft"

S2_SR = "COPERNICUS/S2_SR_HARMONIZED"
CS_PLUS = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
MTBS = "USFS/GTAC/MTBS/burned_area_boundaries/v1"

# Manifest status values, in order. Only a person sets "verified".
STATUS_DRY_RUN = "dry_run_no_export"
STATUS_SUBMITTED = "export_submitted_unverified"
STATUS_VERIFIED = "verified"  # set by hand after the checks below pass

VERIFICATION_CHECKS = [
    "Export task finished in the Earth Engine Tasks tab with no errors",
    "GeoTIFF width/height and transform match manifest['grid']",
    "pre_* and post_* bands overlay with no visible misalignment (roads, ridgelines)",
    "Clear coverage inside and outside the perimeter is acceptable for both windows",
    "No obvious smoke, haze, snow or residual cloud in either window",
    "Unburned controls outside the perimeter show only small seasonal change",
    "Perimeter band lines up with the visible burn scar in post_*",
]

REQUIRED_KEYS = {
    "earth_engine_project": str,
    "fire": dict,
    "windows": dict,
    "grid": dict,
    "masking": dict,
    "bands": list,
    "export": dict,
}


# --------------------------------------------------------------------------
# Config handling (no Earth Engine needed)
# --------------------------------------------------------------------------

def parse_date(value: str, field: str) -> dt.date:
    try:
        return dt.date.fromisoformat(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be an ISO date like 2020-09-24, got {value!r}")


def shift_year(day: dt.date, years: int) -> dt.date:
    try:
        return day.replace(year=day.year + years)
    except ValueError:  # Feb 29 -> Feb 28
        return day.replace(year=day.year + years, day=28)


def resolve_windows(cfg: dict) -> dict:
    """Return concrete pre/post date windows. End dates are exclusive."""
    w = cfg["windows"]
    mode = w.get("mode")
    post_start = parse_date(w.get("post_start"), "windows.post_start")
    post_end = parse_date(w.get("post_end"), "windows.post_end")

    if mode == "matched_season":
        # Same calendar window, N years earlier, so pre and post share a season.
        years_back = int(w.get("years_back", 1))
        pre_start = shift_year(post_start, -years_back)
        pre_end = shift_year(post_end, -years_back)
    elif mode == "explicit":
        pre_start = parse_date(w.get("pre_start"), "windows.pre_start")
        pre_end = parse_date(w.get("pre_end"), "windows.pre_end")
    else:
        raise ValueError("windows.mode must be 'matched_season' or 'explicit'")

    for name, (a, b) in {"pre": (pre_start, pre_end), "post": (post_start, post_end)}.items():
        if b <= a:
            raise ValueError(f"{name} window end must be after its start")

    return {
        "mode": mode,
        "pre": {"start": pre_start.isoformat(), "end_exclusive": pre_end.isoformat()},
        "post": {"start": post_start.isoformat(), "end_exclusive": post_end.isoformat()},
    }


def validate_config(cfg: dict) -> dict:
    """Check the config without touching Earth Engine. Returns resolved windows."""
    for key, kind in REQUIRED_KEYS.items():
        if key not in cfg:
            raise ValueError(f"config is missing '{key}'")
        if not isinstance(cfg[key], kind):
            raise ValueError(f"config '{key}' must be a {kind.__name__}")

    fire = cfg["fire"]
    for key in ("label", "mtbs_name", "year", "state", "containment_date", "role"):
        if key not in fire:
            raise ValueError(f"fire.{key} is required")
    if fire["role"] not in ("development", "final_evaluation"):
        raise ValueError("fire.role must be 'development' or 'final_evaluation'")
    containment = parse_date(fire["containment_date"], "fire.containment_date")

    windows = resolve_windows(cfg)
    post_start = dt.date.fromisoformat(windows["post"]["start"])
    if post_start <= containment:
        raise ValueError("post window must start after fire.containment_date")
    pre_end = dt.date.fromisoformat(windows["pre"]["end_exclusive"])
    # Ignition date comes from MTBS at run time; this is a coarse early check.
    if pre_end > dt.date(int(fire["year"]), 12, 31):
        raise ValueError("pre window ends after the fire year; check windows")

    grid = cfg["grid"]
    if not str(grid.get("crs", "")).startswith("EPSG:326"):
        raise ValueError("grid.crs should be a northern-hemisphere UTM code like EPSG:32612")
    if float(grid.get("resolution_m", 0)) != 10:
        raise ValueError("grid.resolution_m must be 10 for this pilot")
    if float(grid.get("buffer_m", -1)) < 0:
        raise ValueError("grid.buffer_m must be >= 0")

    m = cfg["masking"]
    if not 0 < float(m.get("cs_cdf_min", 0)) < 1:
        raise ValueError("masking.cs_cdf_min must be between 0 and 1")

    if cfg["export"].get("destination") != "drive":
        raise ValueError("export.destination must be 'drive' (paid destinations are disabled)")

    if "REPLACE" in cfg["earth_engine_project"]:
        print("NOTE: earth_engine_project is still a placeholder; set it before running.",
              file=sys.stderr)
    return windows


def config_hash(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


# --------------------------------------------------------------------------
# Earth Engine steps
# --------------------------------------------------------------------------

def find_fire(ee, cfg: dict):
    """Return (feature, properties) for exactly one MTBS fire."""
    fire = cfg["fire"]
    year = int(fire["year"])
    start = dt.datetime(year, 1, 1, tzinfo=dt.timezone.utc)
    end = dt.datetime(year + 1, 1, 1, tzinfo=dt.timezone.utc)
    candidates = (
        ee.FeatureCollection(MTBS)
        .filter(ee.Filter.rangeContains(
            "Ig_Date", int(start.timestamp() * 1000), int(end.timestamp() * 1000) - 1))
        .filter(ee.Filter.stringStartsWith("Event_ID", fire["state"].upper()))
    )
    names = candidates.aggregate_array("Incid_Name").getInfo()
    ids = candidates.aggregate_array("Event_ID").getInfo()
    wanted = fire["mtbs_name"].strip().lower()
    matches = [i for i, n in zip(ids, names) if str(n).strip().lower() == wanted]

    if len(matches) != 1:
        near = sorted({n for n in names if wanted.split()[0] in str(n).lower()})
        raise RuntimeError(
            f"Expected 1 MTBS fire named {fire['mtbs_name']!r} in {fire['state']} {year}, "
            f"found {len(matches)}. Similar names: {near[:20]}")

    feature = ee.Feature(candidates.filter(ee.Filter.eq("Event_ID", matches[0])).first())
    props = feature.toDictionary(
        ["Event_ID", "Incid_Name", "Incid_Type", "Ig_Date", "BurnBndAc"]).getInfo()
    props["ignition_date_utc"] = dt.datetime.fromtimestamp(
        props["Ig_Date"] / 1000, tz=dt.timezone.utc).date().isoformat()
    return feature, props


def build_grid(ee, perimeter, cfg: dict) -> dict:
    """Snap a fixed grid around the buffered perimeter in the configured UTM CRS."""
    crs = cfg["grid"]["crs"]
    res = float(cfg["grid"]["resolution_m"])
    proj = ee.Projection(crs)
    buffered = perimeter.buffer(float(cfg["grid"]["buffer_m"]), 1)
    box = buffered.transform(proj, 1).bounds(1, proj).getInfo()
    xs = [p[0] for p in box["coordinates"][0]]
    ys = [p[1] for p in box["coordinates"][0]]
    if max(abs(v) for v in xs + ys) < 1000:
        raise RuntimeError("Grid bounds look like degrees, not meters; check the CRS transform")

    xmin = math.floor(min(xs) / res) * res
    ymax = math.ceil(max(ys) / res) * res
    width = int(math.ceil((max(xs) - xmin) / res))
    height = int(math.ceil((ymax - min(ys)) / res))
    xmax = xmin + width * res
    ymin = ymax - height * res

    return {
        "crs": crs,
        "resolution_m": res,
        "crs_transform": [res, 0, xmin, 0, -res, ymax],
        "width": width,
        "height": height,
        "bounds_projected": [xmin, ymin, xmax, ymax],
        "buffer_m": float(cfg["grid"]["buffer_m"]),
    }


def grid_region(ee, grid: dict):
    xmin, ymin, xmax, ymax = grid["bounds_projected"]
    return ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], ee.Projection(grid["crs"]), False)


def masked_collection(ee, region, window: dict, cfg: dict):
    m = cfg["masking"]
    bands = cfg["bands"]
    exclude = [int(v) for v in m.get("exclude_scl", [0, 1, 3, 8, 9, 10, 11])]
    threshold = float(m["cs_cdf_min"])

    col = (
        ee.ImageCollection(S2_SR)
        .filterBounds(region)
        .filterDate(window["start"], window["end_exclusive"])
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", float(m.get("max_scene_cloud_pct", 60))))
        .linkCollection(ee.ImageCollection(CS_PLUS), ["cs_cdf"])
    )

    def mask_image(img):
        bad_scl = img.select("SCL").remap(exclude, [1] * len(exclude), 0)
        clear = img.select("cs_cdf").gte(threshold).And(bad_scl.Not())
        return img.select(bands).updateMask(clear)

    return col, col.map(mask_image)


def clear_fraction(ee, img, geom, grid: dict, scale_m: float):
    """Fraction of geom covered by unmasked pixels of img's first band."""
    band = img.select(0).mask().gt(0).unmask(0)
    return band.reduceRegion(
        reducer=ee.Reducer.mean(), geometry=geom, scale=scale_m,
        crs=grid["crs"], maxPixels=1e10, bestEffort=True,
    ).values().get(0)


def describe_scenes(raw_col) -> list:
    ids = raw_col.aggregate_array("system:index").getInfo()
    times = raw_col.aggregate_array("system:time_start").getInfo()
    clouds = raw_col.aggregate_array("CLOUDY_PIXEL_PERCENTAGE").getInfo()
    scenes = []
    for sid, t, c in zip(ids, times, clouds):
        scenes.append({
            "scene_id": sid,
            "date_utc": dt.datetime.fromtimestamp(t / 1000, tz=dt.timezone.utc).date().isoformat(),
            "scene_cloud_pct": round(float(c), 2),
        })
    return sorted(scenes, key=lambda s: (s["date_utc"], s["scene_id"]))


def run(cfg: dict, windows: dict, do_export: bool, out_dir: Path) -> dict:
    import ee  # imported here so --validate-only works without the package

    ee.Initialize(project=cfg["earth_engine_project"])

    feature, fire_props = find_fire(ee, cfg)
    ignition = dt.date.fromisoformat(fire_props["ignition_date_utc"])
    if dt.date.fromisoformat(windows["pre"]["end_exclusive"]) > ignition:
        raise RuntimeError(
            f"Pre window ends {windows['pre']['end_exclusive']}, after ignition {ignition}. "
            "Pre-fire imagery must be entirely before ignition.")

    perimeter = feature.geometry()
    grid = build_grid(ee, perimeter, cfg)
    region = grid_region(ee, grid)
    outside = region.difference(perimeter, 1)
    cov_scale = float(cfg.get("coverage_scale_m", 60))

    windows_out = {}
    layers = []
    for name in ("pre", "post"):
        raw, masked = masked_collection(ee, region, windows[name], cfg)
        scenes = describe_scenes(raw)
        if not scenes:
            raise RuntimeError(f"No Sentinel-2 scenes found for the {name} window {windows[name]}")
        composite = masked.median()
        count = masked.select(cfg["bands"][0]).count().rename(f"{name}_clear_obs")
        valid = composite.select(0).mask().gt(0).unmask(0).rename(f"{name}_valid")
        bands = composite.unmask(0).rename([f"{name}_{b}" for b in cfg["bands"]])
        layers += [bands, valid, count.unmask(0)]

        stats = ee.Dictionary({
            "inside_perimeter": clear_fraction(ee, composite, perimeter, grid, cov_scale),
            "outside_perimeter": clear_fraction(ee, composite, outside, grid, cov_scale),
            "whole_region": clear_fraction(ee, composite, region, grid, cov_scale),
        }).getInfo()
        windows_out[name] = {
            **windows[name],
            "scene_count": len(scenes),
            "scenes": scenes,
            "clear_coverage_fraction": {k: round(float(v), 4) for k, v in stats.items()},
        }

    perimeter_band = (
        ee.Image.constant(0).paint(ee.FeatureCollection([feature]), 1).rename("perimeter"))
    stack = ee.Image.cat(*layers, perimeter_band).toUint16()

    manifest = {
        "script_version": SCRIPT_VERSION,
        "config_sha256_12": config_hash(cfg),
        "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "status": STATUS_DRY_RUN,
        "fire": {**cfg["fire"], "mtbs": fire_props},
        "grid": grid,
        "windows": windows_out,
        "masking": cfg["masking"],
        "bands_in_export": stack.bandNames().getInfo(),
        "reflectance_note": "S2 SR digital numbers (reflectance x 10000), uint16; masked pixels "
                            "are 0 and flagged by *_valid. B11/B12 are 20 m resampled onto the 10 m grid.",
        "export": None,
        "verification": {
            "status": "unverified",
            "checks": {c: None for c in VERIFICATION_CHECKS},
            "verified_by": None,
            "notes": "",
        },
        "config": cfg,
    }

    if do_export:
        label = cfg["fire"]["label"]
        prefix = f"{label}_{manifest['config_sha256_12']}"
        task = ee.batch.Export.image.toDrive(
            image=stack,
            description=prefix,
            folder=cfg["export"]["drive_folder"],
            fileNamePrefix=prefix,
            region=region,
            crs=grid["crs"],
            crsTransform=grid["crs_transform"],
            maxPixels=1e10,
            fileFormat="GeoTIFF",
            formatOptions={"cloudOptimized": True},
        )
        task.start()
        manifest["status"] = STATUS_SUBMITTED
        manifest["export"] = {
            "destination": "google_drive",
            "drive_folder": cfg["export"]["drive_folder"],
            "file_name_prefix": prefix,
            "task_id": task.id,
            "note": "Submitted only. Check the Earth Engine Tasks tab, then run the verification checks.",
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{cfg['fire']['label']}_{manifest['config_sha256_12']}_manifest.json"
    path.write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {path} (status: {manifest['status']})")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--validate-only", action="store_true",
                    help="Check the config and print resolved windows; no Earth Engine calls.")
    ap.add_argument("--export", action="store_true",
                    help="Submit the Google Drive export. Without this flag nothing is exported.")
    ap.add_argument("--out-dir", type=Path, default=Path("manifests"))
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text())
    windows = validate_config(cfg)
    print(json.dumps({"fire": cfg["fire"]["label"], "windows": windows,
                      "config_sha256_12": config_hash(cfg)}, indent=2))
    if args.validate_only:
        return 0
    run(cfg, windows, args.export, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
