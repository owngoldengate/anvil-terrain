"""
Offline tests for anvil_data.py using synthetic GeoTIFFs laid out like real
Earth Search Sentinel-2 L2A assets (UTM 12N, tile origin 699960/4400040, 10 m and
20 m bands, uint16 with scale 0.0001 and offset -0.1, uint8 SCL).

Run:  python -m pytest -q tests/test_anvil_data.py   (or python tests/test_anvil_data.py)
"""

import sys
import tempfile
from pathlib import Path

import json
import numpy as np
import rasterio
from rasterio.transform import Affine

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anvil_data as ad  # noqa: E402

ORIGIN_X, ORIGIN_Y = 699960.0, 4400040.0
EPSG = 32612
FIRE = {"test_fire": {
    "role": "development", "center_lat": 39.336, "center_lon": -108.526,
    "pre_window": ("2019-09-24", "2019-11-01"), "post_window": ("2020-09-24", "2020-11-01"),
    "pinned_pre": None, "pinned_post": None, "notes": "synthetic"}}


def truth_fields(x, y, burned_scene):
    """True reflectance per band at UTM coordinates x, y (arrays)."""
    base = 0.5 + 0.5 * np.sin(x / 300.0) * np.cos(y / 400.0)        # smooth terrain texture
    road = (np.abs(x - 713000.0) < 15).astype(float)                 # sharp N-S road at x=713000
    refl = {
        "blue": 0.04 + 0.02 * base, "green": 0.06 + 0.03 * base, "red": 0.07 + 0.04 * base,
        "nir": 0.30 + 0.10 * base, "swir16": 0.20 + 0.05 * base, "swir22": 0.12 + 0.04 * base,
    }
    for k in refl:
        refl[k] = refl[k] + 0.15 * road
    if burned_scene:
        burn = ((x - 713200.0) ** 2 + (y - 4357000.0) ** 2) < 1500.0 ** 2
        refl["nir"] = np.where(burn, refl["nir"] * 0.4, refl["nir"])
        refl["swir22"] = np.where(burn, refl["swir22"] * 1.8, refl["swir22"])
        refl["red"] = np.where(burn, refl["red"] * 0.8, refl["red"])
    return refl


def write_tif(path, arr, res, dtype):
    tr = Affine(res, 0, ORIGIN_X + 2000, 0, -res, ORIGIN_Y - 33000)
    with rasterio.open(path, "w", driver="GTiff", width=arr.shape[1], height=arr.shape[0],
                       count=1, dtype=dtype, crs=f"EPSG:{EPSG}", transform=tr, nodata=0,
                       tiled=True, blockxsize=256, blockysize=256, compress="deflate") as dst:
        dst.write(arr.astype(dtype), 1)


def make_item(tmp, item_id, date, burned, cloud_box=None, baseline="05.00"):
    d = Path(tmp) / item_id
    d.mkdir()
    assets = {}
    for res, keys in ((10, ["blue", "green", "red", "nir"]), (20, ["swir16", "swir22"])):
        n = 30000 // res
        xs = ORIGIN_X + 2000 + (np.arange(n) + 0.5) * res
        ys = ORIGIN_Y - 33000 - (np.arange(n) + 0.5) * res
        X, Y = np.meshgrid(xs, ys)
        t = truth_fields(X, Y, burned)
        for k in keys:
            dn = np.round((t[k] + 0.1) / 0.0001)            # real L2A: DN = (refl + 0.1) / 1e-4
            write_tif(d / f"{k}.tif", dn, res, "uint16")
            assets[k] = {"href": str(d / f"{k}.tif"),
                         "raster:bands": [{"nodata": 0, "data_type": "uint16",
                                           "scale": 0.0001, "offset": -0.1}]}
    n = 1500
    scl = np.full((n, n), 4, dtype=np.uint8)
    if cloud_box:
        r0, r1, c0, c1 = cloud_box
        scl[r0:r1, c0:c1] = 9
    write_tif(d / "scl.tif", scl, 20, "uint8")
    assets["scl"] = {"href": str(d / "scl.tif"),
                     "raster:bands": [{"nodata": 0, "data_type": "uint8"}]}
    return {"id": item_id, "assets": assets,
            "properties": {"datetime": f"{date}T18:13:17Z", "eo:cloud_cover": 1.0,
                           "s2:processing_baseline": baseline, "grid:code": "MGRS-12SYJ",
                           "proj:epsg": EPSG}}


class FakeItem:
    def __init__(self, d): self.d = d
    def to_dict(self): return self.d


class FakeSearch:
    def __init__(self, items): self._items = items
    def items(self): return iter(FakeItem(i) for i in self._items)


class FakeClient:
    def __init__(self, items): self.items = items
    def search(self, collections=None, bbox=None, datetime=None, ids=None, limit=None):
        if ids:
            return FakeSearch([i for i in self.items if i["id"] in ids])
        start, end = datetime.split("/")
        return FakeSearch([i for i in self.items
                           if start[:10] <= i["properties"]["datetime"][:10] <= end[:10]])


def build(tmp):
    # The SCL cloud box covers rows/cols 600-700 of the 20 m SCL raster, which falls
    # inside the test grid, so the cloudy scene really is less clear over the AOI.
    items = [
        make_item(tmp, "PRE_CLOUDY_0", "2019-10-02", False, cloud_box=(600, 700, 0, 1500), baseline="02.13"),
        make_item(tmp, "PRE_CLEAR_1", "2019-10-12", False, baseline="05.00"),
        make_item(tmp, "PRE_CLEAR_0", "2019-10-12", False, baseline="02.13"),   # duplicate date
        make_item(tmp, "POST_CLEAR_1", "2020-10-21", True, cloud_box=(0, 20, 0, 20), baseline="05.00"),
    ]
    return items, FakeClient(items)


def test_everything():
    with tempfile.TemporaryDirectory() as tmp:
        items, client = build(tmp)

        # Deduplication keeps the reprocessed (higher baseline) copy of 2019-10-12.
        kept = [i["id"] for i in ad.dedupe(items)]
        assert "PRE_CLEAR_1" in kept and "PRE_CLEAR_0" not in kept, kept

        pair = ad.fetch_pair("test_fire", size_m=5120, use_pinned=False, client=client, fires=FIRE)
        m = pair["manifest"]
        assert m["pre"]["id"] == "PRE_CLEAR_1", m["candidates"]["pre"]   # clearest + dedupe
        assert m["post"]["id"] == "POST_CLEAR_1"
        assert pair["pre"].shape == (6, 512, 512)

        # Reflectance recovered from DN with scale and offset, on the exact grid.
        g = m["grid"]
        tr = g["transform"]
        xs = tr[2] + (np.arange(g["width"]) + 0.5) * tr[0]
        ys = tr[5] + (np.arange(g["height"]) + 0.5) * tr[4]
        X, Y = np.meshgrid(xs, ys)
        truth = truth_fields(X, Y, False)
        err10 = np.nanmax(np.abs(pair["pre"][ad.RED] - truth["red"]))
        assert err10 < 2e-4, f"10 m band error {err10}"
        # 20 m bands are bilinear-resampled; compare away from the sharp road.
        away = np.abs(X - 713000.0) > 60
        err20 = np.nanmax(np.abs(pair["pre"][ad.SWIR22][away] - truth["swir22"][away]))
        assert err20 < 5e-3, f"20 m band error {err20}"

        # Alignment: the road column is the same in a 10 m band and a 20 m band.
        col10 = np.argmax(np.nanmean(pair["pre"][ad.RED], axis=0))
        col20 = np.argmax(np.nanmean(pair["pre"][ad.SWIR22], axis=0))
        expected = int((713000.0 - tr[2]) // tr[0])
        assert abs(col10 - expected) <= 1 and abs(col20 - expected) <= 2, (col10, col20, expected)

        # Outline matches the planted 1.5 km burn circle.
        planted = ((X - 713200.0) ** 2 + (Y - 4357000.0) ** 2) < 1500.0 ** 2
        inter = (pair["outline"].astype(bool) & planted).sum()
        union = (pair["outline"].astype(bool) | planted).sum()
        iou = inter / union
        assert iou > 0.8, f"outline IoU {iou:.3f}"

        # Saving and loading round-trips, and the preview renders.
        out = Path(tmp) / "out" / "pair.npz"
        ad.save_pair(pair, out)
        back = ad.load_pair(out)
        assert np.allclose(np.nan_to_num(back["pre"]), np.nan_to_num(pair["pre"]))
        assert back["manifest"]["status"] == "fetched_unverified"
        ad.preview_png(pair, Path(tmp) / "out" / "pair.png")

        print(f"OK  dedupe, best-scene pick, scale/offset (10 m err {err10:.1e}, 20 m err {err20:.1e}), "
              f"10/20 m alignment (cols {col10}/{col20} vs {expected}), outline IoU {iou:.3f}, "
              f"save/load, preview")



# ---------------------------------------------------------------------------
# Regression tests requested by Codex (2026-11-25): cache isolation and
# validation before reuse, and the independent perimeter outline.
# ---------------------------------------------------------------------------

def _fake_pair(spec, pre_id="PRE_A", post_id="POST_A"):
    n = int(spec["size_m"] // 10)
    z = np.zeros((6, n, n), np.float32)
    return {"pre": z, "post": z.copy(), "pre_scl": np.zeros((n, n), np.uint8),
            "post_scl": np.zeros((n, n), np.uint8), "valid": np.ones((n, n), bool),
            "outline": np.zeros((n, n), np.uint8), "dnbr": np.zeros((n, n), np.float32),
            "manifest": {"pre": {"id": pre_id}, "post": {"id": post_id}, "status": "test"}}


def test_cache_isolation():
    import copy
    import shutil as sh
    fires = {"f": dict(FIRE["test_fire"], pinned_pre="PRE_A", pinned_post="POST_A")}
    calls = []

    def fetch(spec, **kw):
        calls.append(spec["source"])
        return _fake_pair(spec, **kw)

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        real = ad.cache_spec("f", 640, "earth_search", fires=fires)
        synth = ad.cache_spec("f", 640, "synthetic", fires=fires)

        # 1. Separate folders and keys for synthetic and real data.
        assert ad.cache_path(d, real).parent.name == "earth_search"
        assert ad.cache_path(d, synth).parent.name == "synthetic"
        assert ad.cache_path(d, real) != ad.cache_path(d, synth)
        assert real["pinned_pre"] == "PRE_A" and synth["pinned_pre"] is None

        # 2. A synthetic pair is never reused as real data, even if copied into the real path.
        ad.load_or_fetch(d, synth, fetch)
        assert calls == ["synthetic"]
        rp = ad.cache_path(d, real); rp.parent.mkdir(parents=True, exist_ok=True)
        sh.copy(ad.cache_path(d, synth), rp)
        p = ad.load_or_fetch(d, real, fetch)
        assert calls == ["synthetic", "earth_search"], calls
        assert p["manifest"]["source"] == "earth_search"
        assert list(rp.parent.glob("*.rejected-*.npz")), "rejected file was not set aside"

        # 3. A matching cache is reused without fetching.
        ad.load_or_fetch(d, real, fetch)
        assert calls == ["synthetic", "earth_search"], "valid cache was not reused"

        # 4. Changed configuration (a different pinned scene) -> different key, fresh fetch.
        fires2 = copy.deepcopy(fires); fires2["f"]["pinned_post"] = "POST_B"
        real2 = ad.cache_spec("f", 640, "earth_search", fires=fires2)
        assert real2["spec_hash"] != real["spec_hash"]
        ad.load_or_fetch(d, real2, lambda s: fetch(s, post_id="POST_B"))
        assert calls[-1] == "earth_search" and len(calls) == 3

        # 5. A file at the right path whose scene IDs don't match the pinned ones is rejected.
        rp2 = ad.cache_path(d, real2)
        bad = ad.load_pair(rp2); bad["manifest"]["post"]["id"] = "SOMETHING_ELSE"
        ad.save_pair(bad, rp2)
        assert any("pinned" in x for x in ad.cache_problems(ad.load_pair(rp2), real2))
        ad.load_or_fetch(d, real2, lambda s: fetch(s, post_id="POST_B"))
        assert len(calls) == 4, "scene-ID mismatch was reused"

        # 6. Wrong array size is rejected.
        assert any("shape" in x for x in ad.cache_problems(_fake_pair(ad.cache_spec("f", 1280, "earth_search", fires=fires)), real))

        # 7. A fetch that comes back with the wrong scene fails loudly instead of being cached.
        real3 = ad.cache_spec("f", 640, "earth_search", fires=fires, center=(39.3, -108.5))
        try:
            ad.load_or_fetch(d, real3, lambda s: fetch(s, pre_id="WRONG"))
            raise AssertionError("wrong fetched scene was accepted")
        except RuntimeError:
            pass
        assert not ad.cache_path(d, real3).exists()
    print("OK  cache isolation: separate folders, synthetic never reused as real, valid cache reused, "
          "config change refetches, pinned-scene mismatch rejected, wrong shape rejected, bad fetch not cached")


def test_perimeter_outline():
    from pyproj import Transformer
    grid = ad.make_grid(40.6, -105.6, 5120)
    t = Transformer.from_crs(f"EPSG:{grid['epsg']}", "EPSG:4326", always_xy=True)
    tr = grid["transform"]
    cx, cy, r = tr[2] + 2560, tr[5] - 2560, 1500.0
    ring = [list(t.transform(cx + r * np.cos(a), cy + r * np.sin(a))) for a in np.linspace(0, 2 * np.pi, 129)]
    gj = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [ring]}}]}
    mask = ad.rasterize_perimeter(gj, grid).astype(bool)
    xs = tr[2] + (np.arange(grid["width"]) + 0.5) * tr[0]
    ys = tr[5] + (np.arange(grid["height"]) + 0.5) * tr[4]
    X, Y = np.meshgrid(xs, ys)
    truth = (X - cx) ** 2 + (Y - cy) ** 2 < r ** 2
    iou = (mask & truth).sum() / (mask | truth).sum()
    assert iou > 0.97, iou
    lat, lon = ad.perimeter_center(gj)
    back = Transformer.from_crs("EPSG:4326", f"EPSG:{grid['epsg']}", always_xy=True).transform(lon, lat)
    assert abs(back[0] - cx) < 30 and abs(back[1] - cy) < 30, (back, cx, cy)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "x.geojson").write_text(json.dumps(gj))
        got, src = ad.load_perimeter("x", Path(tmp))
        assert got is not None and src.startswith("file")
        none, why = ad.load_perimeter("missing", Path(tmp), fires={})
        assert none is None and "no perimeter file" in why
    print(f"OK  perimeter outline: rasterized IoU {iou:.3f}, center within 30 m, file lookup and missing-file refusal")


def test_offset_handling():
    """Codex found real Earth Search items arrive with the BOA offset already removed;
    applying the metadata offset again darkened everything by 0.1 reflectance."""
    with tempfile.TemporaryDirectory() as tmp:
        grid = ad.make_grid(39.336, -108.526, 640)
        # Case 1: provider flag says already applied -> offset must NOT be applied again.
        it = make_item(tmp, "FLAG_TRUE", "2020-10-21", False)
        for k in ("blue", "green", "red", "nir", "swir16", "swir22"):
            # rewrite DNs as already-corrected values: DN = refl / 1e-4
            import rasterio as rio
            with rio.open(it["assets"][k]["href"], "r+") as ds:
                arr = ds.read(1).astype(np.int64) - 1000
                ds.write(np.clip(arr, 1, None).astype("uint16"), 1)
        it["properties"]["earthsearch:boa_offset_applied"] = True
        notes = {}
        red = ad.read_asset(it, "red", grid, notes=notes)
        assert notes["red"]["offset_used"] == 0.0 and "flag" in notes["red"]["reason"]
        assert np.nanmin(red) > 0.06, f"double offset still applied (min {np.nanmin(red):.3f})"
        # Case 2: no flag, already-corrected pixels (dark DN < 900) -> inferred applied.
        del it["properties"]["earthsearch:boa_offset_applied"]
        notes = {}
        blue = ad.read_asset(it, "blue", grid, notes=notes)
        assert notes["blue"]["offset_used"] == 0.0 and "inferred" in notes["blue"]["reason"], notes
        assert np.nanmin(blue) > 0.03
        # Case 3: no flag, un-shifted pixels (DN includes +1000) -> offset applied.
        it2 = make_item(tmp, "NO_FLAG_SHIFTED", "2019-10-12", False)
        notes = {}
        red2 = ad.read_asset(it2, "red", grid, notes=notes)
        assert notes["red"]["offset_used"] == -0.1, notes
        assert abs(np.nanmean(red2) - np.nanmean(red)) < 2e-3, "the two encodings disagree"
        # Scene-level sanity check reports no negative reflectance.
        sc = ad.load_scene(it2, grid)
        assert sc["meta"]["negative_reflectance_fraction"] == 0.0
    print("OK  offset handling: provider flag respected, missing flag inferred from pixels both ways, "
          "both encodings give the same reflectance, no negative values")


def test_terrain():
    """DEM tiles in lat/lon (like Copernicus GLO-30) are mosaicked onto the UTM grid, and slope
    and northness come out right for a known surface: ground rising 5 m per 100 m northward."""
    from rasterio.transform import from_origin
    grid = ad.make_grid(39.336, -108.526, 2560)
    with tempfile.TemporaryDirectory() as tmp:
        items = []
        for k, west in enumerate((-108.60, -108.526)):      # two tiles split near the grid centre
            n = 600; step = 0.0002778
            lats = 39.45 - (np.arange(n) + 0.5) * step
            z = 1000 + 0.05 * (lats - 39.0)[:, None] * 111320 * np.ones((1, 300))
            path = Path(tmp) / f"dem{k}.tif"
            with rasterio.open(path, "w", driver="GTiff", width=300, height=n, count=1, dtype="float32",
                               crs="EPSG:4326", transform=from_origin(west, 39.45, step, step)) as dst:
                dst.write(z.astype("float32"), 1)
            items.append({"id": f"dem{k}", "assets": {"data": {"href": str(path)}}})
        terr = ad.load_terrain(grid, items=items)
        inner = (slice(20, -20), slice(20, -20))
        slope = float(np.median(terr["slope_deg"][inner]))
        north = float(np.median(terr["northness"][inner]))
        assert abs(slope - np.degrees(np.arctan(0.05))) < 0.2, slope
        assert north < -0.98, north                      # rises to the north = faces south
        assert not np.isnan(terr["elevation"]).any(), "gap at the tile seam"
        # Cache: reused for the same grid, rebuilt for a different one.
        calls = []
        fetch = lambda g: (calls.append(1), ad.load_terrain(g, items=items))[1]
        ad.load_or_fetch_terrain(Path(tmp) / "c", grid, fetch)
        ad.load_or_fetch_terrain(Path(tmp) / "c", grid, fetch)
        assert len(calls) == 1, "terrain cache not reused"
        ad.load_or_fetch_terrain(Path(tmp) / "c", ad.make_grid(39.34, -108.52, 2560), fetch)
        assert len(calls) == 2, "terrain cache reused for a different grid"
    print(f"OK  terrain: two lat/lon DEM tiles mosaicked with no seam gap, slope {slope:.2f} deg "
          f"(expected 2.86), northness {north:.2f} (expected -1), cache reused only for the same grid")


if __name__ == "__main__":
    test_everything()
    test_cache_isolation()
    test_perimeter_outline()
    test_offset_handling()
    test_terrain()
