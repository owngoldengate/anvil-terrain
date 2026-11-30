"""
Offline fixture tests for anvil_multifire.py (no network, CPU).

Run from claude/multifire/:  python tests/test_multifire.py
"""

import ast
import copy
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parents[1]
COLAB = HERE.parent / "colab"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(COLAB))
import anvil_data as ad          # noqa: E402
import anvil_multifire as mf     # noqa: E402

SIZE = 640                       # 64 x 64 px per fire
TILE = 32
CENTERS = {"fire_a": (39.30, -108.50), "fire_b": (40.10, -106.20), "fire_c": (38.70, -107.30),
           "held_out": (40.59, -105.40)}


def perimeter_geojson(key):
    """A disk of radius 200 m centred 60 m east of the grid centre: the 'official' perimeter."""
    from pyproj import Transformer
    g = ad.make_grid(*CENTERS[key], SIZE)
    tr = g["transform"]; cx, cy = tr[2] + SIZE / 2 + 60, tr[5] - SIZE / 2
    t = Transformer.from_crs(f"EPSG:{g['epsg']}", "EPSG:4326", always_xy=True)
    ring = [list(t.transform(cx + 200 * np.cos(a), cy + 200 * np.sin(a))) for a in np.linspace(0, 2 * np.pi, 65)]
    return {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
            "geometry": {"type": "Polygon", "coordinates": [ring]}}]}


def manifest():
    fires = []
    for k in ("fire_a", "fire_b", "fire_c", "held_out"):
        fires.append({"key": k, "role": "holdout" if k == "held_out" else "development",
                      "perimeter": f"perimeters/{k}.geojson", "center": list(CENTERS[k]), "size_m": SIZE,
                      "pre_window": ["2019-06-01", "2019-07-15"], "post_window": ["2021-06-01", "2021-07-15"],
                      "pinned_pre": f"PRE_{k}", "pinned_post": f"POST_{k}", "notes": "fixture"})
    return {"manifest_version": 1, "target_rule": "next_summer", "fires": fires}


def fake_pair(spec, key, size_m, center, fd):
    """Synthetic pair whose real burn (a blob in the NW quarter) does NOT match the perimeter,
    so any use of a target-derived outline would be visible."""
    rng = np.random.default_rng(sum(map(ord, key)))
    g = ad.make_grid(center[0], center[1], size_m); n = g["width"]
    yy, xx = np.mgrid[0:n, 0:n] / n
    pre = (np.array([0.04, 0.06, 0.07, 0.30, 0.20, 0.12])[:, None, None]
           * (0.8 + 0.4 * (0.5 + 0.5 * np.sin(xx * 9 + rng.uniform(0, 6)))) ).astype(np.float32)
    post = pre.copy(); blob = (xx - 0.3) ** 2 + (yy - 0.3) ** 2 < 0.04
    post[3][blob] *= 0.45; post[5][blob] *= 1.8
    valid = np.ones((n, n), bool)
    outline, dnbr = ad.burn_outline(pre, post, valid, block=4, min_blocks=2)
    man = {"fire": key, "grid": g, "pre": {"id": fd[key]["pinned_pre"]}, "post": {"id": fd[key]["pinned_post"]},
           "status": "fixture"}
    return {"pre": pre, "post": post, "pre_scl": np.full((n, n), 4, np.uint8), "post_scl": np.full((n, n), 4, np.uint8),
            "valid": valid, "outline": outline, "dnbr": dnbr, "manifest": man}


def fake_terrain(grid):
    n = grid["width"]; yy, xx = np.mgrid[0:n, 0:n] * grid["res"]
    return ad.terrain_from_elevation(1800 + 50 * np.sin(xx / 200.0) + 30 * np.cos(yy / 150.0), grid["res"]) | {"source_ids": ["fixture"]}


def project(tmp):
    p = Path(tmp) / "proj"; (p / "perimeters").mkdir(parents=True)
    for k in CENTERS:
        (p / "perimeters" / f"{k}.geojson").write_text(json.dumps(perimeter_geojson(k)))
    return p


def notebook_functions():
    """Extract to_model, make_tiles and the TinyUNet classes from the live notebook build."""
    nb = json.loads((COLAB / "Anvil_Walkthrough.ipynb").read_text())
    src = lambda c: "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    want = {"to_model", "make_tiles", "Block", "TinyUNet", "augment"}
    chunks = []
    for c in nb["cells"]:
        if c["cell_type"] != "code" or src(c).startswith("%%"):
            continue
        try:
            tree = ast.parse(src(c))
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in want:
                chunks.append(ast.get_source_segment(src(c), node))
    ns = {"np": np, "torch": torch, "nn": nn, "F": F, "ad": ad, "TILE": TILE, "BASE": 24, "NORTHNESS": 9}
    exec("\n\n".join(chunks), ns)
    return ns


def main():
    tmp = tempfile.mkdtemp(prefix="mf_test_")
    out = []
    try:
        m = manifest(); proj = project(tmp)
        kw = dict(fetch_pair_fn=fake_pair, terrain_fn=fake_terrain)

        # 1. Manifest validation reports every problem.
        mf.validate_manifest(m)
        bad = copy.deepcopy(m)
        bad["fires"][1]["key"] = "fire_a"; bad["fires"][2]["pinned_post"] = None
        bad["fires"][0]["pre_window"] = ["2021-06-01", "2021-08-01"]; bad["fires"][3]["role"] = "test"
        try:
            mf.validate_manifest(bad); raise AssertionError("bad manifest accepted")
        except ValueError as e:
            msg = str(e)
            for needle in ("duplicate", "pinned", "pre_window must end", "role must be"):
                assert needle in msg, (needle, msg)
        out.append("manifest validation lists every problem (duplicates, missing pinned scenes, window order, role)")

        # 2. Fire-grouped splits; holdout can't be used.
        split = mf.make_split(m, ["fire_c"])
        assert split == {"train": ["fire_a", "fire_b"], "val": ["fire_c"], "holdout_excluded": ["held_out"]}
        for badval in (["held_out"], ["nope"]):
            try:
                mf.make_split(m, badval); raise AssertionError(f"{badval} accepted as validation")
            except ValueError:
                pass
        assert len(mf.leave_one_fire_out(m)) == 3
        try:
            mf.load_fire(m, "held_out", proj, **kw); raise AssertionError("holdout fire was loaded")
        except ValueError:
            pass
        out.append("fire-grouped split: no fire in both sets; holdout refused for validation and never loaded")

        # 3. Official perimeter is the mask; the traced outline is gone.
        data = mf.build_data(m, split, proj, tile=TILE, **kw)
        assert set(data.tiles) == {"fire_a", "fire_b", "fire_c"}
        pair = mf.load_fire(m, "fire_a", proj, **kw)
        assert "outline" not in pair
        official = ad.rasterize_perimeter(perimeter_geojson("fire_a"), pair["manifest"]["grid"])
        ft = data.tiles["fire_a"]
        for i, (r, c) in enumerate(ft["pos"]):
            assert np.array_equal(ft["X"][i, 6].float().numpy(), official[r:r+TILE, c:c+TILE].astype(np.float32))
        traced = fake_pair(None, "fire_a", SIZE, CENTERS["fire_a"], mf.fires_dict(m))["outline"]
        assert (traced != official).mean() > 0.05, "fixture should make traced and official masks differ"
        out.append("burn channel equals the rasterized official perimeter on every tile (differs from traced outline by "
                   f"{(traced != official).mean():.0%} of pixels)")

        # 4. Backward compatibility with the live notebook: identical tiles and interchangeable weights.
        nbf = notebook_functions()
        nb_pair = dict(pair, outline=official)
        nb_tiles = nbf["make_tiles"](nb_pair, tile=TILE, min_valid=0.95, val_frac=0.0, outline=official)["train"]
        diff = float((nb_tiles[0] - ft["X"].float()).abs().max())
        assert nb_tiles[0].shape == ft["X"].shape and diff < 1e-3, diff      # float16 storage
        assert torch.equal(nb_tiles[1].half().float(), ft["Y"].float())
        nb_model = nbf["TinyUNet"](); ours = mf.TinyUNet()
        assert [(k, v.shape) for k, v in nb_model.state_dict().items()] == [(k, v.shape) for k, v in ours.state_dict().items()]
        ours.load_state_dict(nb_model.state_dict())
        xin = ft["X"][:2].float()
        assert torch.allclose(nb_model(xin), ours(xin), atol=1e-6)
        out.append(f"matches the live notebook: same 11-channel tiles (max diff {diff:.1e}, float16 storage), "
                   "same TinyUNet keys/shapes, notebook weights load and give identical outputs")

        # 5. Training with best checkpoint on validation fires; per-fire metrics.
        cfg = mf.TrainConfig(steps=30, batch=4, base=8, ckpt_every=10, eval_every=10, seed=0)
        ra, rb, rc = Path(tmp) / "run_a", Path(tmp) / "run_b", Path(tmp) / "run_c"
        res = mf.train(m, data, cfg, ra, log=lambda s: None)
        assert res["finished"]
        best = torch.load(ra / "best.pt", weights_only=False)
        hist = torch.load(ra / "final.pt", weights_only=False)["history"]
        assert abs(best["val_macro"] - min(h["val_macro"] for h in hist)) < 1e-12
        assert set(best["metrics"]["per_fire"]) == {"fire_c"} and best["split"]["val"] == ["fire_c"]
        model, _ = mf.load_best(ra, expected_spec=mf.data_spec(m, data, cfg))
        table = mf.format_metrics(mf.per_fire_metrics(model, data, ["fire_a", "fire_b", "fire_c"], "cpu"))
        assert "fire_c" in table and "equal-weight average" in table
        out.append("best.pt = lowest equal-weight validation score in the history; metrics reported per fire")

        # 6. Exact resume after an interruption.
        mf.train(m, data, cfg, rb, session_limit=15, log=lambda s: None)
        mf.train(m, data, cfg, rb, log=lambda s: None)
        fa, fb = torch.load(ra / "final.pt", weights_only=False), torch.load(rb / "final.pt", weights_only=False)
        assert all(torch.equal(fa["model"][k], fb["model"][k]) for k in fa["model"]) and fa["history"] == fb["history"]
        out.append("interrupted at step 15, resumed from step 10: identical final weights and history")

        # 7. A run folder from different data/split/settings is refused.
        shutil.copytree(ra, rc)
        data2 = mf.build_data(m, mf.make_split(m, ["fire_b"]), proj, tile=TILE, **kw)
        cfg_more = mf.TrainConfig(**{**cfg.__dict__, "steps": 40})
        try:
            mf.train(m, data2, cfg_more, rc, log=lambda s: None); raise AssertionError("stale run folder reused")
        except RuntimeError as e:
            assert "different data" in str(e)
        out.append("a run folder from a different split or settings is refused")


        # 8. Augmentation keeps the terrain-direction input consistent with the terrain itself
        #    (Codex found the old rotations broke this), in both the adapter and the notebook.
        n = 32; yy, xx = np.mgrid[0:n, 0:n].astype(float)
        elev = 100 * np.sin(xx / 6.0) + 80 * np.cos(yy / 5.0) + 3 * yy      # slopes facing many ways
        terr = ad.terrain_from_elevation(elev, 10.0)
        x = torch.zeros(1, 11, n, n); x[0, 7] = torch.tensor((elev - elev.mean()) / 300.0); x[0, 9] = torch.tensor(terr["northness"])
        y = torch.zeros(1, 6, n, n); v = torch.ones(1, 1, n, n)
        def consistent(xa):
            rec = ad.terrain_from_elevation(xa[0, 7].numpy() * 300.0, 10.0)["northness"]
            inner = (slice(2, -2), slice(2, -2))
            return np.allclose(rec[inner], xa[0, 9].numpy()[inner], atol=1e-4)
        for name, aug in (("adapter", mf._augment), ("notebook", nbf["augment"])):
            for k in (0, 2):
                for flip in (False, True):
                    xa, _, _ = aug(x, y, v, k, flip)
                    assert consistent(xa), (name, k, flip)
        bad, _, _ = (torch.rot90(x, 1, dims=(2, 3)), None, None)
        assert not consistent(bad), "test cannot detect a 90-degree rotation error"
        try:
            mf._augment(x, y, v, 1, False); raise AssertionError("90-degree rotation accepted")
        except AssertionError as e:
            if "accepted" in str(e): raise
        out.append("augmentation (adapter and notebook): northness recomputed from the turned/mirrored elevation "
                   "matches the northness input for all 4 allowed cases; an old-style 90-degree turn is detected and refused")
        print("OK  " + "\nOK  ".join(out))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
