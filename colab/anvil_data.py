"""
Anvil data helpers: free, no-account Sentinel-2 access.

Source: Element 84 Earth Search STAC API (collection "sentinel-2-l2a"), which indexes
the Sentinel-2 L2A Cloud-Optimized GeoTIFFs in the AWS Open Data bucket
"sentinel-cogs". No account, key or billing is needed. Only the small window around
each area of interest is downloaded.

STATUS: DRAFT v3, 2026-11-29 (Claude). v3 fixes a double-applied brightness offset found by Codex on real data. The code is tested offline against synthetic
GeoTIFFs that mimic the real asset layout. It has NOT downloaded real pixels yet,
because the authoring sandbox cannot reach AWS. The scene IDs below were confirmed to
exist through the public catalog.

Command-line pilot (writes a small Pine Gulch pair, preview PNG and manifest):
    python anvil_data.py pilot --out pilot_output
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import shutil
import urllib.request
from pathlib import Path

import numpy as np

EARTH_SEARCH_URL = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-l2a"

# Earth Search asset keys -> Sentinel-2 band names. Order is the model's channel order.
BAND_ASSETS = ["blue", "green", "red", "nir", "swir16", "swir22"]
BAND_NAMES = ["B02", "B03", "B04", "B08", "B11", "B12"]
NIR, SWIR22 = BAND_ASSETS.index("nir"), BAND_ASSETS.index("swir22")
RED, GREEN, BLUE, SWIR16 = (BAND_ASSETS.index(k) for k in ("red", "green", "blue", "swir16"))

# Scene Classification (SCL) classes.
SCL_NAMES = {0: "no data", 1: "saturated/defective", 2: "dark area", 3: "cloud shadow",
             4: "vegetation", 5: "not vegetated", 6: "water", 7: "unclassified",
             8: "cloud (medium)", 9: "cloud (high)", 10: "thin cirrus", 11: "snow/ice"}
# Default: exclude no-data, defective, cloud shadow, clouds, cirrus and snow.
# Caution: Sen2Cor sometimes labels fresh burn scars as "dark area" (2) or even
# "cloud shadow" (3). Check the SCL map inside the burn before trusting the mask.
DEFAULT_EXCLUDE_SCL = (0, 1, 3, 8, 9, 10, 11)

GDAL_ENV = {
    "AWS_NO_SIGN_REQUEST": "YES",
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_HTTP_MAX_RETRY": "4",
    "GDAL_HTTP_RETRY_DELAY": "2",
}

# Fires used in the walkthrough. Scene IDs for Pine Gulch were confirmed in the Earth
# Search catalog on 2026-11-20 (both processing baseline 05.00, low cloud). The
# Cameron Peak center point is approximate and unverified: check the burn map.
FIRES = {
    "pine_gulch_2020": {
        "role": "development",
        "center_lat": 39.336, "center_lon": -108.526,   # reported ignition area
        "pre_window": ("2019-09-24", "2019-11-01"),     # same season, one year earlier
        "post_window": ("2020-09-24", "2020-11-01"),    # after containment (2020-09-23)
        "pinned_pre": "S2A_12SYJ_20191012_1_L2A",
        "pinned_post": "S2B_12SYJ_20201021_1_L2A",
        "notes": "Grass, sage, pinyon-juniper and fir. Post scene is about four weeks after containment (early post-fire).",
    },
    "cameron_peak_2020": {
        "role": "final_evaluation",
        # No fixed center: the evaluation area is centered on the fire's official perimeter.
        "center_lat": None, "center_lon": None,
        "pre_window": ("2020-07-01", "2020-08-13"),     # ends before ignition (2020-08-13)
        "post_window": ("2021-07-01", "2021-08-13"),    # next growing season (contained Dec 2020)
        "pinned_pre": None,
        "pinned_post": None,
        # Candidate free perimeter source (USDA Forest Service 2020 fire perimeters, ArcGIS
        # REST, GeoJSON in WGS84). UNVERIFIED: field name and availability not yet tested.
        "perimeter_url": ("https://apps.fs.usda.gov/ArcX/rest/services/EDW/"
                          "EDW_FireOccurrenceAndPerimeter_01/MapServer/21/query?"
                          "where=UPPER(FIRENAME)%20LIKE%20%27%25CAMERON%20PEAK%25%27"
                          "&outFields=*&outSR=4326&f=geojson"),
        "notes": "Conifer forest. Post window is ~8 months after containment, so 'after' "
                 "means something different than for Pine Gulch (open decision B).",
    },
}


# --------------------------------------------------------------------------
# Grid
# --------------------------------------------------------------------------

def utm_epsg(lon: float, lat: float) -> int:
    zone = int(math.floor((lon + 180) / 6) + 1)
    return (32600 if lat >= 0 else 32700) + zone


def make_grid(center_lat: float, center_lon: float, size_m: float, res: float = 10.0,
              epsg: int | None = None) -> dict:
    """A square grid in UTM, snapped to 20 m so 10 m and 20 m bands line up exactly."""
    from pyproj import Transformer
    epsg = epsg or utm_epsg(center_lon, center_lat)
    x, y = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform(
        center_lon, center_lat)
    half = size_m / 2
    xmin = math.floor((x - half) / 20) * 20
    ymax = math.ceil((y + half) / 20) * 20
    n = int(round(size_m / res))
    return {"epsg": epsg, "res": res, "width": n, "height": n,
            "transform": [res, 0.0, float(xmin), 0.0, -res, float(ymax)],
            "bounds": [float(xmin), float(ymax - n * res), float(xmin + n * res), float(ymax)]}


def grid_bbox_wgs84(grid: dict) -> list:
    from pyproj import Transformer
    t = Transformer.from_crs(f"EPSG:{grid['epsg']}", "EPSG:4326", always_xy=True)
    xmin, ymin, xmax, ymax = grid["bounds"]
    xs, ys = zip(*[t.transform(x, y) for x in (xmin, xmax) for y in (ymin, ymax)])
    return [min(xs), min(ys), max(xs), max(ys)]


# --------------------------------------------------------------------------
# Catalog
# --------------------------------------------------------------------------

def search_items(grid: dict, start: str, end: str, client=None) -> list[dict]:
    """All L2A items intersecting the grid in [start, end). Returns plain dicts."""
    from pystac_client import Client
    client = client or Client.open(EARTH_SEARCH_URL)
    end_incl = (dt.date.fromisoformat(end) - dt.timedelta(days=1)).isoformat()
    search = client.search(collections=[COLLECTION], bbox=grid_bbox_wgs84(grid),
                           datetime=f"{start}T00:00:00Z/{end_incl}T23:59:59Z", limit=100)
    return [it.to_dict() for it in search.items()]


def get_items_by_id(ids: list[str], client=None) -> list[dict]:
    from pystac_client import Client
    client = client or Client.open(EARTH_SEARCH_URL)
    return [it.to_dict() for it in client.search(collections=[COLLECTION], ids=ids).items()]


def baseline(item: dict) -> str:
    return str(item["properties"].get("s2:processing_baseline", "00.00"))


def dedupe(items: list[dict]) -> list[dict]:
    """Earth Search can list the same acquisition twice (original and reprocessed).
    Keep the highest processing baseline per (date, tile)."""
    best = {}
    for it in items:
        p = it["properties"]
        key = (p["datetime"][:10], p.get("grid:code") or p.get("s2:mgrs_tile"))
        if key not in best or baseline(it) > baseline(best[key]):
            best[key] = it
    return sorted(best.values(), key=lambda i: i["properties"]["datetime"])


# --------------------------------------------------------------------------
# Reading pixels
# --------------------------------------------------------------------------

def _asset_scale_offset(asset: dict) -> tuple[float, float, float]:
    bands = asset.get("raster:bands") or [{}]
    b = bands[0]
    return float(b.get("scale", 1.0)), float(b.get("offset", 0.0)), b.get("nodata", 0)


def offset_already_applied(item: dict, raw: np.ndarray, nodata=0) -> tuple[bool, str]:
    """Has the provider already removed the processing-baseline >= 04.00 BOA offset (-1000 DN)?

    Element 84 marks this with the item property 'earthsearch:boa_offset_applied'. When the
    flag is missing, decide from the pixels: un-shifted data has no valid DN below ~1000,
    because the +1000 shift lifts even the darkest surfaces above it."""
    flag = item["properties"].get("earthsearch:boa_offset_applied")
    if flag is not None:
        return bool(flag), "item flag earthsearch:boa_offset_applied"
    if baseline(item) < "04.00":
        return True, "processing baseline < 04.00 has no offset"
    vals = raw[raw != nodata]
    if vals.size == 0:
        return False, "no valid pixels; assumed not applied"
    low = float(np.percentile(vals, 0.5))
    return low < 900, f"inferred from pixels (0.5th percentile DN = {low:.0f})"


def read_asset(item: dict, key: str, grid: dict, resampling: str = "nearest",
               scaled: bool = True, notes: dict | None = None) -> np.ndarray:
    """Read one asset onto the grid. Scaled assets return float32 reflectance with NaN
    for no-data; unscaled assets (SCL) return raw integers with 0 for no-data."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.vrt import WarpedVRT

    asset = item["assets"][key]
    scale, offset, nodata = _asset_scale_offset(asset)
    transform = Affine(*grid["transform"][:6])
    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(asset["href"]) as src:
            with WarpedVRT(src, crs=f"EPSG:{grid['epsg']}", transform=transform,
                           width=grid["width"], height=grid["height"],
                           resampling=getattr(Resampling, resampling),
                           src_nodata=nodata, nodata=nodata) as vrt:
                raw = vrt.read(1)
    if not scaled:
        return raw
    if offset != 0.0:
        applied, why = offset_already_applied(item, raw, nodata)
        if applied:
            offset = 0.0
        if notes is not None:
            notes[key] = {"offset_used": offset, "reason": why}
    out = raw.astype(np.float32) * scale + offset
    out[raw == nodata] = np.nan
    return out


def clear_mask(scl: np.ndarray, exclude=DEFAULT_EXCLUDE_SCL) -> np.ndarray:
    return ~np.isin(scl, list(exclude))


def clear_fraction(item: dict, grid: dict, exclude=DEFAULT_EXCLUDE_SCL) -> float:
    scl = read_asset(item, "scl", grid, "nearest", scaled=False)
    return float(clear_mask(scl, exclude).mean())


def pick_best(items: list[dict], grid: dict, exclude=DEFAULT_EXCLUDE_SCL) -> tuple[dict, list]:
    """Choose the deduplicated item with the most clear pixels over the grid."""
    table = []
    for it in dedupe(items):
        frac = clear_fraction(it, grid, exclude)
        table.append({"id": it["id"], "date": it["properties"]["datetime"][:10],
                      "baseline": baseline(it), "tile_cloud_pct":
                      it["properties"].get("eo:cloud_cover"), "aoi_clear_fraction": round(frac, 4)})
    if not table:
        raise RuntimeError("No scenes found for this window and area.")
    best_id = max(table, key=lambda r: r["aoi_clear_fraction"])["id"]
    return next(i for i in items if i["id"] == best_id), table


def load_scene(item: dict, grid: dict, exclude=DEFAULT_EXCLUDE_SCL) -> dict:
    bands, notes = [], {}
    for key in BAND_ASSETS:
        res = "nearest" if key in ("blue", "green", "red", "nir") else "bilinear"
        bands.append(read_asset(item, key, grid, res, scaled=True, notes=notes))
    bands = np.stack(bands).astype(np.float32)
    scl = read_asset(item, "scl", grid, "nearest", scaled=False).astype(np.uint8)
    valid = clear_mask(scl, exclude) & np.all(np.isfinite(bands), axis=0)
    p = item["properties"]
    meta = {"id": item["id"], "datetime": p["datetime"], "processing_baseline": baseline(item),
            "tile_cloud_pct": p.get("eo:cloud_cover"), "epsg_native": p.get("proj:epsg"),
            "valid_fraction": round(float(valid.mean()), 4), "offset_handling": notes}
    # Sanity check: real land reflectance is almost never negative.
    neg = float(np.mean(bands[:, valid] < 0)) if valid.any() else 0.0
    meta["negative_reflectance_fraction"] = round(neg, 4)
    if neg > 0.01:
        print(f"WARNING: {neg:.1%} of valid pixels in {item['id']} have negative reflectance; "
              "check the offset handling.")
    return {"bands": bands, "scl": scl, "valid": valid, "meta": meta}


# --------------------------------------------------------------------------
# Burn outline (the "scenario mask")
# --------------------------------------------------------------------------

def nbr(bands: np.ndarray) -> np.ndarray:
    n, s = bands[NIR], bands[SWIR22]
    with np.errstate(divide="ignore", invalid="ignore"):
        return (n - s) / (n + s)


def burn_outline(pre: np.ndarray, post: np.ndarray, valid: np.ndarray,
                 dnbr_threshold: float = 0.1, block: int = 10, min_blocks: int = 25):
    """A coarse burned-area outline, similar in detail to a mapped fire perimeter.

    dNBR = NBR(before) - NBR(after); burned pixels have dNBR above ~0.1. The result is
    smoothed to 100 m blocks, gaps are closed, holes filled and specks removed, so it
    tells the model *where* the fire is without giving it pixel-level burn severity.
    It is still derived from the after image, so it stands in for a perimeter or a
    user-drawn mask; it is not an independent input.
    """
    from scipy import ndimage

    dnbr = nbr(pre) - nbr(post)
    burned = np.where(valid, dnbr > dnbr_threshold, False)
    h, w = burned.shape
    hb, wb = h // block, w // block
    frac = burned[:hb * block, :wb * block].reshape(hb, block, wb, block).mean(axis=(1, 3))
    coarse = frac > 0.5
    coarse = ndimage.binary_closing(coarse, structure=np.ones((3, 3)), iterations=2)
    coarse = ndimage.binary_fill_holes(coarse)
    labels, n = ndimage.label(coarse)
    if n:
        sizes = ndimage.sum(coarse, labels, range(1, n + 1))
        coarse = np.isin(labels, 1 + np.flatnonzero(sizes >= min_blocks))
    outline = np.zeros((h, w), dtype=np.uint8)
    outline[:hb * block, :wb * block] = np.kron(coarse, np.ones((block, block), dtype=np.uint8))
    return outline, dnbr.astype(np.float32)


# --------------------------------------------------------------------------
# Whole pair
# --------------------------------------------------------------------------

def fetch_pair(fire_key: str, size_m: float = 20480, use_pinned: bool = True,
               exclude=DEFAULT_EXCLUDE_SCL, client=None, fires: dict | None = None,
               center: tuple | None = None) -> dict:
    fire = (fires or FIRES)[fire_key]
    lat, lon = center if center else (fire["center_lat"], fire["center_lon"])
    if lat is None or lon is None:
        raise ValueError(f"{fire_key} has no fixed center; pass center=(lat, lon), e.g. from its perimeter")
    grid = make_grid(lat, lon, size_m)
    chosen, candidates = {}, {}
    for when in ("pre", "post"):
        pinned = fire.get(f"pinned_{when}") if use_pinned else None
        if pinned:
            items = get_items_by_id([pinned], client=client)
            if not items:
                raise RuntimeError(f"Pinned scene {pinned} not found in the catalog")
            chosen[when], candidates[when] = items[0], "pinned"
        else:
            start, end = fire[f"{when}_window"]
            chosen[when], candidates[when] = pick_best(
                search_items(grid, start, end, client=client), grid, exclude)

    pre = load_scene(chosen["pre"], grid, exclude)
    post = load_scene(chosen["post"], grid, exclude)
    if pre["meta"]["processing_baseline"][:2] != post["meta"]["processing_baseline"][:2]:
        print("WARNING: pre and post use different processing-baseline generations; "
              "check for a brightness offset between them.")
    valid = pre["valid"] & post["valid"]
    outline, dnbr = burn_outline(pre["bands"], post["bands"], valid)

    manifest = {
        "fire": fire_key, "role": fire["role"], "notes": fire["notes"],
        "source": "earth_search",
        "source_detail": f"{EARTH_SEARCH_URL} collection {COLLECTION} (AWS Open Data, no account)",
        "center": [lat, lon],
        "grid": grid, "size_m": size_m,
        "pre": pre["meta"], "post": post["meta"],
        "candidates": candidates,
        "both_valid_fraction": round(float(valid.mean()), 4),
        "outline_fraction": round(float(outline.mean()), 4),
        "status": "fetched_unverified",
        "verification_checks": {
            "pre/post RGB look aligned (roads, ridgelines)": None,
            "no smoke, haze, snow or cloud left in the valid area": None,
            "SCL inside the burn is not mostly 'dark area' or 'cloud shadow'": None,
            "outline matches the visible burn scar": None,
            "unburned areas show only small seasonal change": None,
        },
        "fetched_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    return {"pre": pre["bands"], "post": post["bands"], "pre_scl": pre["scl"],
            "post_scl": post["scl"], "valid": valid, "outline": outline, "dnbr": dnbr,
            "manifest": manifest}



# --------------------------------------------------------------------------
# Cache: one folder per data source, keyed by a hash of everything that
# determines the download, and validated before reuse.
# --------------------------------------------------------------------------

DATA_VERSION = "3"   # v3: offset fix; older cached downloads are rejected and refetched
SOURCES = ("earth_search", "synthetic")


def cache_spec(fire_key: str, size_m: float, source: str, center: tuple | None = None,
               exclude=DEFAULT_EXCLUDE_SCL, fires: dict | None = None) -> dict:
    """Everything that determines a cached pair. Any change gives a different hash."""
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}")
    fire = (fires or FIRES).get(fire_key, {})
    lat, lon = center if center else (fire.get("center_lat"), fire.get("center_lon"))
    spec = {
        "data_version": DATA_VERSION, "source": source, "fire": fire_key,
        "size_m": float(size_m),
        "center": [None if lat is None else round(float(lat), 6),
                   None if lon is None else round(float(lon), 6)],
        "pre_window": list(fire.get("pre_window", [])), "post_window": list(fire.get("post_window", [])),
        # Synthetic test data has no real scenes, so pinned scene IDs only apply to real data.
        "pinned_pre": fire.get("pinned_pre") if source != "synthetic" else None,
        "pinned_post": fire.get("pinned_post") if source != "synthetic" else None,
        "exclude_scl": sorted(int(v) for v in exclude), "bands": list(BAND_ASSETS),
    }
    spec["spec_hash"] = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]
    return spec


def cache_path(data_dir: Path, spec: dict) -> Path:
    return Path(data_dir) / spec["source"] / f"{spec['fire']}_{int(spec['size_m'])}m_{spec['spec_hash']}.npz"


def cache_problems(pair: dict, spec: dict) -> list[str]:
    """Reasons a cached pair must not be reused for this spec (empty list = OK)."""
    m = pair.get("manifest", {})
    problems = []
    if m.get("source") != spec["source"]:
        problems.append(f"source is {m.get('source')!r}, expected {spec['source']!r}")
    if m.get("cache_spec") != spec:
        problems.append("download settings differ from the current configuration")
    for when in ("pre", "post"):
        pinned = spec.get(f"pinned_{when}")
        got = (m.get(when) or {}).get("id")
        if pinned and got != pinned:
            problems.append(f"{when} scene is {got!r}, expected pinned {pinned!r}")
    n = int(round(spec["size_m"] / 10))
    for key in ("pre", "post"):
        if key in pair and tuple(pair[key].shape) != (len(BAND_ASSETS), n, n):
            problems.append(f"{key} array has shape {tuple(pair[key].shape)}, expected {(len(BAND_ASSETS), n, n)}")
    return problems


def load_or_fetch(data_dir: Path, spec: dict, fetch_fn) -> dict:
    """Reuse a cached pair only if it passes every check; otherwise set it aside and refetch.
    fetch_fn(spec) must return a pair dict."""
    path = cache_path(data_dir, spec)
    if path.exists():
        pair = load_pair(path)
        problems = cache_problems(pair, spec)
        if not problems:
            print(f"Reusing cached {spec['source']} data: {path.name}")
            pair["manifest"]["cache_path"] = str(path)
            return pair
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        print(f"Not reusing {path.name}: " + "; ".join(problems))
        for p in (path, path.with_suffix(".json"), path.with_suffix(".png")):
            if p.exists():
                shutil.move(str(p), str(p.with_name(f"{p.stem}.rejected-{stamp}{p.suffix}")))
    pair = fetch_fn(spec)
    pair["manifest"]["source"] = spec["source"]
    pair["manifest"]["cache_spec"] = spec
    problems = cache_problems(pair, spec)
    if problems:
        raise RuntimeError("Fetched data failed its own checks: " + "; ".join(problems))
    save_pair(pair, path)
    pair["manifest"]["cache_path"] = str(path)
    return pair


# --------------------------------------------------------------------------
# Scenario outline from an independent perimeter (never from target pixels)
# --------------------------------------------------------------------------

def load_perimeter(fire_key: str, perimeter_dir: Path, fires: dict | None = None):
    """Return (geojson, source_description) or (None, reason).
    Looks for <perimeter_dir>/<fire_key>.geojson first, then the fire's perimeter_url
    (saving a copy). The file must come from an official perimeter, not from the imagery."""
    path = Path(perimeter_dir) / f"{fire_key}.geojson"
    if path.exists():
        gj = json.loads(path.read_text())
        return gj, f"file {path.name}"
    url = (fires or FIRES).get(fire_key, {}).get("perimeter_url")
    if not url:
        return None, f"no perimeter file at {path} and no perimeter_url configured"
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            gj = json.loads(r.read().decode())
    except Exception as e:  # network or server problem
        return None, f"could not download perimeter ({e.__class__.__name__}: {e})"
    feats = [f for f in gj.get("features", []) if f.get("geometry")]
    if not feats:
        return None, "perimeter query returned no polygons"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(gj))
    return gj, f"downloaded from {url.split('?')[0]} ({len(feats)} polygon feature(s))"


def _features(gj: dict) -> list[dict]:
    if gj.get("type") == "FeatureCollection":
        return [f for f in gj["features"] if f.get("geometry")]
    if gj.get("type") == "Feature":
        return [gj]
    return [{"type": "Feature", "geometry": gj, "properties": {}}]


def perimeter_center(gj: dict) -> tuple:
    """Center of the perimeter's bounding box, as (lat, lon). Assumes WGS84 lon/lat."""
    xs, ys = [], []

    def walk(c):
        if isinstance(c[0], (int, float)):
            xs.append(c[0]); ys.append(c[1])
        else:
            for cc in c:
                walk(cc)
    for f in _features(gj):
        walk(f["geometry"]["coordinates"])
    return ((min(ys) + max(ys)) / 2, (min(xs) + max(xs)) / 2)


def rasterize_perimeter(gj: dict, grid: dict) -> np.ndarray:
    """Burn the perimeter polygons (WGS84) onto the grid as a 0/1 mask."""
    from rasterio.features import rasterize
    from rasterio.transform import Affine
    from rasterio.warp import transform_geom
    shapes = [(transform_geom("EPSG:4326", f"EPSG:{grid['epsg']}", f["geometry"]), 1) for f in _features(gj)]
    return rasterize(shapes, out_shape=(grid["height"], grid["width"]),
                     transform=Affine(*grid["transform"][:6]), fill=0, dtype="uint8")


# --------------------------------------------------------------------------
# Terrain inputs (Copernicus GLO-30 DEM, free on AWS Open Data via Earth Search).
# Cached separately from the satellite pairs, keyed by the grid.
# --------------------------------------------------------------------------

DEM_COLLECTION = "cop-dem-glo-30"
TERRAIN_VERSION = "1"


def _https(href: str) -> str:
    """s3://bucket/key -> public https URL (no AWS credentials needed)."""
    if href.startswith("s3://"):
        bucket, key = href[5:].split("/", 1)
        return f"https://{bucket}.s3.amazonaws.com/{key}"
    return href


def terrain_from_elevation(elev: np.ndarray, res: float) -> dict:
    """Slope (degrees) and northness (cos of the downslope direction from north; +1 faces
    north, -1 faces south, 0 flat or east/west) from an elevation grid in meters."""
    gy, gx = np.gradient(elev.astype(np.float64), res)   # rows run south, so north = -gy
    dz_east, dz_north = gx, -gy
    grad = np.hypot(dz_east, dz_north)
    slope = np.degrees(np.arctan(grad))
    with np.errstate(invalid="ignore", divide="ignore"):
        northness = np.where(grad > 1e-6, -dz_north / grad, 0.0)
    return {"elevation": elev.astype(np.float32), "slope_deg": slope.astype(np.float32),
            "northness": northness.astype(np.float32)}


def load_terrain(grid: dict, client=None, items: list | None = None) -> dict:
    """Mosaic every DEM tile touching the grid onto it (bilinear), then derive slope/northness."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.vrt import WarpedVRT
    if items is None:
        from pystac_client import Client
        client = client or Client.open(EARTH_SEARCH_URL)
        items = [it.to_dict() for it in client.search(collections=[DEM_COLLECTION],
                                                      bbox=grid_bbox_wgs84(grid), limit=50).items()]
    if not items:
        raise RuntimeError("No elevation tiles found for this area.")
    h, w = grid["height"], grid["width"]
    elev = np.full((h, w), np.nan, np.float32)
    fill = -32768.0
    with rasterio.Env(**GDAL_ENV):
        for it in items:
            with rasterio.open(_https(it["assets"]["data"]["href"])) as src:
                with WarpedVRT(src, crs=f"EPSG:{grid['epsg']}", transform=Affine(*grid["transform"][:6]),
                               width=w, height=h, resampling=Resampling.bilinear,
                               src_nodata=src.nodata, nodata=fill) as vrt:
                    a = vrt.read(1).astype(np.float32)
            a[a <= fill + 1] = np.nan
            elev = np.where(np.isnan(elev), a, elev)
    if np.isnan(elev).any():
        frac = float(np.isnan(elev).mean())
        if frac > 0.01:
            raise RuntimeError(f"Elevation missing for {frac:.1%} of the area.")
        elev = np.where(np.isnan(elev), np.nanmean(elev), elev)
    out = terrain_from_elevation(elev, grid["res"])
    out["source_ids"] = [it["id"] for it in items]
    return out


def terrain_spec(grid: dict) -> dict:
    spec = {"terrain_version": TERRAIN_VERSION, "collection": DEM_COLLECTION,
            "epsg": grid["epsg"], "transform": [float(v) for v in grid["transform"]],
            "width": grid["width"], "height": grid["height"]}
    spec["spec_hash"] = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]
    return spec


def load_or_fetch_terrain(data_dir: Path, grid: dict, fetch_fn=None) -> dict:
    """Reuse cached terrain only if it was made for exactly this grid and terrain version."""
    spec = terrain_spec(grid)
    path = Path(data_dir) / "terrain" / f"terrain_{spec['spec_hash']}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            cached = json.loads(str(z["spec"]))
            if cached == spec and z["elevation"].shape == (grid["height"], grid["width"]):
                print(f"Reusing cached terrain: {path.name}")
                return {k: z[k] for k in ("elevation", "slope_deg", "northness")} | {"spec": spec}
        print(f"Not reusing {path.name}: made for a different grid or version")
    t = (fetch_fn or load_terrain)(grid)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, elevation=t["elevation"], slope_deg=t["slope_deg"],
                        northness=t["northness"], spec=json.dumps(spec))
    return {k: t[k] for k in ("elevation", "slope_deg", "northness")} | {"spec": spec}


def ndvi(bands: np.ndarray) -> np.ndarray:
    n, r = bands[NIR], bands[RED]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num((n - r) / (n + r)).astype(np.float32)


def save_pair(pair: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: v for k, v in pair.items() if k != "manifest"},
                        manifest=json.dumps(pair["manifest"]))
    path.with_suffix(".json").write_text(json.dumps(pair["manifest"], indent=2))
    return path


def load_pair(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        pair = {k: z[k] for k in z.files if k != "manifest"}
        pair["manifest"] = json.loads(str(z["manifest"]))
    return pair


def rgb(bands: np.ndarray, gain: float = 3.5) -> np.ndarray:
    img = np.stack([bands[RED], bands[GREEN], bands[BLUE]], axis=-1) * gain
    return np.clip(np.nan_to_num(img), 0, 1)


def swir_false_color(bands: np.ndarray, gain: float = 2.5) -> np.ndarray:
    """SWIR2 / NIR / green: burn scars look dark red-brown, vegetation green."""
    img = np.stack([bands[SWIR22], bands[NIR], bands[GREEN]], axis=-1) * gain
    return np.clip(np.nan_to_num(img), 0, 1)


def preview_png(pair: dict, path: Path) -> Path:
    # Object-oriented Matplotlib: renders to a file without changing the notebook's
    # plotting backend (calling matplotlib.use here would break inline plots).
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    m = pair["manifest"]
    fig = Figure(figsize=(15, 10))
    FigureCanvasAgg(fig)
    ax = fig.subplots(2, 3)
    ax[0, 0].imshow(rgb(pair["pre"])); ax[0, 0].set_title(f"Before (RGB)\n{m['pre']['id']}")
    ax[0, 1].imshow(rgb(pair["post"])); ax[0, 1].set_title(f"After (RGB)\n{m['post']['id']}")
    ax[0, 2].imshow(swir_false_color(pair["post"])); ax[0, 2].set_title("After (SWIR false color)")
    im = ax[1, 0].imshow(np.where(pair["valid"], pair["dnbr"], np.nan), cmap="RdYlGn_r",
                         vmin=-0.3, vmax=0.9)
    ax[1, 0].set_title("dNBR (burn change)"); fig.colorbar(im, ax=ax[1, 0], fraction=0.046)
    ax[1, 1].imshow(pair["outline"], cmap="Reds"); ax[1, 1].set_title("Burn outline (scenario mask)")
    ax[1, 2].imshow(pair["valid"], cmap="gray"); ax[1, 2].set_title("Valid in both (white)")
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"{m['fire']}  |  status: {m['status']}  |  real satellite data", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    return Path(path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch a small Pine Gulch pair (no account).")
    ap.add_argument("command", choices=["pilot"])
    ap.add_argument("--fire", default="pine_gulch_2020", choices=sorted(FIRES))
    ap.add_argument("--size-m", type=float, default=5120)
    ap.add_argument("--auto-select", action="store_true",
                    help="Search the windows and pick the clearest scene instead of pinned IDs.")
    ap.add_argument("--out", type=Path, default=Path("pilot_output"))
    args = ap.parse_args()

    spec = cache_spec(args.fire, args.size_m, "earth_search")
    pair = load_or_fetch(args.out, spec, lambda sp: fetch_pair(args.fire, args.size_m,
                                                               use_pinned=not args.auto_select))
    stem = Path(pair["manifest"]["cache_path"]).with_suffix("")
    preview_png(pair, stem.with_suffix(".png"))
    print(json.dumps({k: pair["manifest"][k] for k in
                      ("pre", "post", "both_valid_fraction", "outline_fraction", "status")}, indent=2))
    print(f"Wrote {stem}.npz, .json and .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
