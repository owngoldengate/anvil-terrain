"""
Anvil multi-fire adapter (separate from the live notebook).

Loads several fires from a manifest, uses each fire's OFFICIAL perimeter as the burn mask
(never the dNBR-traced outline), splits by WHOLE FIRE (no fire is in both training and
validation, and holdout fires are never loaded), trains with best-checkpoint selection on the
development validation fires, and reports metrics per fire.

Backward compatible with the terrain notebook (MODEL_VERSION "terrain-v2"):
  * the same 11 input channels in the same order and scaling: 6 before bands (reflectance
    clipped to 0-0.6, then /0.6), burn mask (channel 6), relative elevation, slope, northness,
    pre-fire NDVI;
  * the same TinyUNet architecture and state_dict keys, so weights move between the two.

STATUS: DRAFT, 2026-11-29 (Claude). Tested offline on small synthetic fixtures. NOT yet run on
real multi-fire data. Requires anvil_data.py (v3 or later) on the import path.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import anvil_data as ad

ADAPTER_VERSION = "multifire-1"
NOTEBOOK_MODEL_VERSION = "terrain-v3"      # input/architecture contract shared with the notebook
N_INPUTS = 11
ROLES = ("development", "holdout")


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def load_manifest(path_or_dict) -> dict:
    m = json.loads(Path(path_or_dict).read_text()) if not isinstance(path_or_dict, dict) else path_or_dict
    validate_manifest(m)
    return m


def validate_manifest(m: dict) -> None:
    """Raise ValueError with every problem found (not just the first)."""
    problems = []
    fires = m.get("fires")
    if not isinstance(fires, list) or not fires:
        raise ValueError("manifest needs a non-empty 'fires' list")
    keys = [f.get("key") for f in fires]
    if len(set(keys)) != len(keys):
        problems.append(f"duplicate fire keys: {sorted({k for k in keys if keys.count(k) > 1})}")
    for f in fires:
        k = f.get("key", "?")
        for req in ("key", "role", "perimeter", "pre_window", "post_window", "size_m"):
            if req not in f:
                problems.append(f"{k}: missing '{req}'")
        if f.get("role") not in ROLES:
            problems.append(f"{k}: role must be one of {ROLES}")
        try:
            pre_end, post_start = f["pre_window"][1], f["post_window"][0]
            if not pre_end < post_start:
                problems.append(f"{k}: pre_window must end before post_window starts")
        except (KeyError, IndexError, TypeError):
            pass
        if f.get("role") == "development" and not (f.get("pinned_pre") and f.get("pinned_post")):
            problems.append(f"{k}: development fires need verified pinned_pre and pinned_post scene IDs")
    if not any(f.get("role") == "development" for f in fires):
        problems.append("no development fires")
    if problems:
        raise ValueError("Manifest problems:\n  " + "\n  ".join(problems))


def manifest_hash(m: dict) -> str:
    return hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()[:12]


def fires_dict(m: dict) -> dict:
    """The manifest's fires in the format anvil_data.fetch_pair / cache_spec expect."""
    out = {}
    for f in m["fires"]:
        lat, lon = f.get("center", [None, None])
        out[f["key"]] = {
            "role": "final_evaluation" if f["role"] == "holdout" else "development",
            "center_lat": lat, "center_lon": lon,
            "pre_window": tuple(f["pre_window"]), "post_window": tuple(f["post_window"]),
            "pinned_pre": f.get("pinned_pre"), "pinned_post": f.get("pinned_post"),
            "notes": f.get("notes", ""),
        }
    return out


def make_split(m: dict, val_fires: list[str]) -> dict:
    """Fire-grouped split. Holdout fires are excluded entirely; they are never loaded here."""
    dev = [f["key"] for f in m["fires"] if f["role"] == "development"]
    hold = [f["key"] for f in m["fires"] if f["role"] == "holdout"]
    bad = [k for k in val_fires if k not in dev]
    if bad:
        raise ValueError(f"validation fires must be development fires; not allowed: {bad}"
                         + (" (holdout fires are reserved for the final test)" if set(bad) & set(hold) else ""))
    train = [k for k in dev if k not in val_fires]
    if not train or not val_fires:
        raise ValueError("need at least one training fire and one validation fire")
    return {"train": train, "val": list(val_fires), "holdout_excluded": hold}


def leave_one_fire_out(m: dict) -> list[dict]:
    """One split per development fire (for cross-validation)."""
    dev = [f["key"] for f in m["fires"] if f["role"] == "development"]
    return [make_split(m, [k]) for k in dev]


# ---------------------------------------------------------------------------
# Loading fires: imagery + terrain + official mask
# ---------------------------------------------------------------------------

def load_fire(m: dict, key: str, project_dir: Path, source: str = "earth_search",
              fetch_pair_fn=None, terrain_fn=None) -> dict:
    """Pair (validated cache), terrain (validated cache) and the official perimeter mask.
    fetch_pair_fn(spec, fire_key, size_m, center, fires) and terrain_fn(grid) are for tests."""
    f = next(x for x in m["fires"] if x["key"] == key)
    if f["role"] == "holdout":
        raise ValueError(f"{key} is a holdout fire; the adapter never loads it for training or validation")
    project_dir = Path(project_dir)
    gj = json.loads((project_dir / f["perimeter"]).read_text())
    center = tuple(f["center"]) if f.get("center") else ad.perimeter_center(gj)
    fd = fires_dict(m)
    spec = ad.cache_spec(key, f["size_m"], source, center=center, fires=fd)
    if fetch_pair_fn is None:
        fetch = lambda sp: ad.fetch_pair(key, f["size_m"], center=center, fires=fd)
    else:
        fetch = lambda sp: fetch_pair_fn(sp, key, f["size_m"], center, fd)
    pair = ad.load_or_fetch(project_dir / "data", spec, fetch)
    grid = pair["manifest"]["grid"]
    pair["terrain"] = ad.load_or_fetch_terrain(project_dir / "data" / source, grid, terrain_fn)
    pair["official_mask"] = ad.rasterize_perimeter(gj, grid)
    pair.pop("outline", None)       # dNBR-traced outline: not used anywhere in this adapter
    pair["fire_key"] = key
    return pair


# ---------------------------------------------------------------------------
# Tiles (same channels and scaling as the notebook's make_tiles)
# ---------------------------------------------------------------------------

def to_model(b):
    return np.clip(np.nan_to_num(b, nan=0.0), 0, 0.6) / 0.6


def fire_tiles(pair: dict, tile: int = 128, min_valid: float = 0.95, dtype=torch.float16) -> dict:
    """All usable tiles of one fire, burn mask = official perimeter. Stored compactly (float16)."""
    pre, post = to_model(pair["pre"]), to_model(pair["post"])
    mask = pair["official_mask"].astype(np.float32)
    valid = pair["valid"].astype(np.float32)
    terr = pair["terrain"]
    elev, slope = terr["elevation"], np.clip(terr["slope_deg"] / 45.0, 0, 2)
    north, green = terr["northness"], ad.ndvi(pair["pre"])
    H, W = valid.shape
    X, Y, V, pos = [], [], [], []
    for r in range(0, H - tile + 1, tile):
        for c in range(0, W - tile + 1, tile):
            v = valid[r:r+tile, c:c+tile]
            if v.mean() < min_valid:
                continue
            e = elev[r:r+tile, c:c+tile]
            rel_elev = np.clip((e - e.mean()) / 300.0, -3, 3)
            X.append(np.concatenate([pre[:, r:r+tile, c:c+tile], mask[None, r:r+tile, c:c+tile],
                                     rel_elev[None], slope[None, r:r+tile, c:c+tile],
                                     north[None, r:r+tile, c:c+tile], green[None, r:r+tile, c:c+tile]]))
            Y.append(post[:, r:r+tile, c:c+tile]); V.append(v[None]); pos.append((r, c))
    if not X:
        raise ValueError(f"{pair.get('fire_key')}: no tiles with >= {min_valid:.0%} valid pixels")
    t = lambda a: torch.tensor(np.stack(a), dtype=dtype)
    return {"X": t(X), "Y": t(Y), "V": t(V), "pos": pos, "fire": pair.get("fire_key"),
            "burn_share": float(np.stack(X)[:, 6].mean())}


@dataclass
class MultiFireData:
    split: dict
    tiles: dict                       # fire_key -> fire_tiles(...)
    spec_hashes: dict = field(default_factory=dict)   # fire_key -> "pairhash|terrainhash"

    def train_fires(self):
        return self.split["train"]

    def val_fires(self):
        return self.split["val"]


def build_data(m: dict, split: dict, project_dir: Path, tile: int = 128, min_valid: float = 0.95,
               **load_kw) -> MultiFireData:
    tiles, hashes = {}, {}
    for key in split["train"] + split["val"]:
        pair = load_fire(m, key, project_dir, **load_kw)
        tiles[key] = fire_tiles(pair, tile, min_valid)
        hashes[key] = f"{pair['manifest']['cache_spec']['spec_hash']}|{pair['terrain']['spec']['spec_hash']}"
        print(f"{key:28s} {len(tiles[key]['X']):4d} tiles | inside official perimeter {tiles[key]['burn_share']:.0%}"
              f" | {'validation' if key in split['val'] else 'training'}")
    return MultiFireData(split, tiles, hashes)


# ---------------------------------------------------------------------------
# Model (identical to the notebook's TinyUNet, so state_dicts are interchangeable)
# ---------------------------------------------------------------------------

class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
                                 nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class TinyUNet(nn.Module):
    def __init__(self, cin=N_INPUTS, cout=6, base=24):
        super().__init__()
        b = base
        self.enc1, self.enc2, self.enc3 = Block(cin, b), Block(b, 2*b), Block(2*b, 4*b)
        self.mid = Block(4*b, 8*b)
        self.up3, self.dec3 = nn.ConvTranspose2d(8*b, 4*b, 2, stride=2), Block(8*b, 4*b)
        self.up2, self.dec2 = nn.ConvTranspose2d(4*b, 2*b, 2, stride=2), Block(4*b, 2*b)
        self.up1, self.dec1 = nn.ConvTranspose2d(2*b, b, 2, stride=2), Block(2*b, b)
        self.head = nn.Conv2d(b, cout, 1)
        with torch.no_grad():
            self.head.weight.mul_(0.01); self.head.bias.zero_()

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        m = self.mid(F.max_pool2d(e3, 2))
        d3 = self.dec3(torch.cat([self.up3(m), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return x[:, :6] + self.head(d1)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def masked_l1(pred, y, v, region=None):
    w = v if region is None else v * region
    return ((pred - y).abs() * w).sum() / (w.sum() * pred.shape[1] + 1e-8)


def copy_baseline(x):
    return x[:, :6]


def score_fire(predict_fn, ft: dict, device, batch: int = 32) -> dict:
    """Unweighted masked L1 over all / inside / outside the official perimeter."""
    tot = {"all": [0.0, 0.0], "inside_burn": [0.0, 0.0], "outside_burn": [0.0, 0.0]}
    with torch.no_grad():
        for i in range(0, len(ft["X"]), batch):
            x = ft["X"][i:i+batch].float().to(device); y = ft["Y"][i:i+batch].float().to(device)
            v = ft["V"][i:i+batch].float().to(device); p = predict_fn(x); burn = x[:, 6:7]
            for k, reg in (("all", None), ("inside_burn", burn), ("outside_burn", 1 - burn)):
                w = v if reg is None else v * reg
                tot[k][0] += float(((p - y).abs() * w).sum()); tot[k][1] += float(w.sum()) * 6
    return {k: (a / b if b else float("nan")) for k, (a, b) in tot.items()}


def per_fire_metrics(model, data: MultiFireData, fires: list[str], device) -> dict:
    """Per-fire model vs copy scores, relative changes, and an equal-weight average across fires."""
    model.eval()
    rows = {}
    for k in fires:
        ms, cs = score_fire(model, data.tiles[k], device), score_fire(copy_baseline, data.tiles[k], device)
        rel = {r: (ms[r] / cs[r] - 1 if cs[r] == cs[r] and cs[r] > 0 else float("nan")) for r in ms}
        rows[k] = {"model": ms, "copy": cs, "relative_change": rel, "tiles": len(data.tiles[k]["X"])}
    model.train()
    macro = {r: float(np.nanmean([rows[k]["model"][r] for k in fires])) for r in ("all", "inside_burn", "outside_burn")}
    macro_rel = {r: float(np.nanmean([rows[k]["relative_change"][r] for k in fires])) for r in ("all", "inside_burn", "outside_burn")}
    return {"per_fire": rows, "macro_model": macro, "macro_relative_change": macro_rel}


def format_metrics(res: dict) -> str:
    lines = [f"{'fire':28s}{'tiles':>6s}{'model all':>11s}{'copy all':>10s}{'in-burn chg':>13s}{'out-burn chg':>14s}"]
    for k, r in res["per_fire"].items():
        lines.append(f"{k:28s}{r['tiles']:6d}{r['model']['all']:11.4f}{r['copy']['all']:10.4f}"
                     f"{r['relative_change']['inside_burn']:+13.1%}{r['relative_change']['outside_burn']:+14.1%}")
    mr = res["macro_relative_change"]
    lines.append(f"{'equal-weight average':28s}{'':6s}{res['macro_model']['all']:11.4f}{'':10s}"
                 f"{mr['inside_burn']:+13.1%}{mr['outside_burn']:+14.1%}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Training (resumable, deterministic sampling, best checkpoint on validation fires)
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    steps: int = 2000
    batch: int = 16
    lr: float = 1e-3
    seed: int = 0
    base: int = 24
    burn_weight: float = 3.0
    ckpt_every: int = 250
    eval_every: int = 50
    balance_fires: bool = True        # pick a training fire uniformly, then a tile from it
    selection_metric: str = "all"     # equal-weight average of this score over validation fires


def data_spec(m: dict, data: MultiFireData, cfg: TrainConfig) -> str:
    blob = json.dumps({"adapter": ADAPTER_VERSION, "model": NOTEBOOK_MODEL_VERSION, "manifest": manifest_hash(m),
                       "split": data.split, "fires": data.spec_hashes, "base": cfg.base,
                       "tile": int(next(iter(data.tiles.values()))["X"].shape[-1])}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _save(path: Path, state: dict):
    tmp = path.with_suffix(".tmp"); torch.save(state, tmp); os.replace(tmp, path)


NORTHNESS = 9


def _augment(x, y, v, k, flip):
    """Direction-safe: k in (0, 2). A 180-degree turn negates northness; an east-west mirror
    (columns) keeps it. 90-degree turns are excluded (north would become east)."""
    assert k in (0, 2)
    x, y, v = (torch.rot90(t, k, dims=(2, 3)) for t in (x, y, v))
    if k == 2:
        x = x.clone(); x[:, NORTHNESS] = -x[:, NORTHNESS]
    if flip:
        x, y, v = (torch.flip(t, dims=(3,)) for t in (x, y, v))
    return x, y, v


def train(m: dict, data: MultiFireData, cfg: TrainConfig, run_dir: Path, device="cpu",
          session_limit: int | None = None, log=print) -> dict:
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    spec = data_spec(m, data, cfg)
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    model = TinyUNet(base=cfg.base).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps, eta_min=cfg.lr * 0.05)
    gen = torch.Generator().manual_seed(cfg.seed)
    step, history, best = 0, [], float("inf")
    latest = run_dir / "latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location=device, weights_only=False)
        if ck.get("data_spec") != spec:
            raise RuntimeError("This run folder holds a checkpoint from different data, split or settings. "
                               "Use a new run folder.")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        gen.set_state(ck["gen_state"].cpu()); step, history, best = ck["step"], ck["history"], ck["best"]
        log(f"Resumed from step {step}")
    tr = data.train_fires()
    sizes = [len(data.tiles[k]["X"]) for k in tr]
    done, t0 = 0, time.time()
    while step < cfg.steps:
        if session_limit is not None and done >= session_limit:
            log(f"Stopped at step {step} (session limit)")
            return {"finished": False, "step": step}
        xs, ys, vs = [], [], []
        for _ in range(cfg.batch):
            if cfg.balance_fires:
                fi = int(torch.randint(len(tr), (1,), generator=gen))
            else:
                fi = int(torch.multinomial(torch.tensor(sizes, dtype=torch.float), 1, generator=gen))
            ti = int(torch.randint(sizes[fi], (1,), generator=gen))
            ft = data.tiles[tr[fi]]
            xs.append(ft["X"][ti]); ys.append(ft["Y"][ti]); vs.append(ft["V"][ti])
        k = 2 * int(torch.randint(2, (1,), generator=gen)); flip = bool(torch.randint(2, (1,), generator=gen))
        x, y, v = _augment(torch.stack(xs).float(), torch.stack(ys).float(), torch.stack(vs).float(), k, flip)
        x, y, v = x.to(device), y.to(device), v.to(device)
        weight = 1 + (cfg.burn_weight - 1) * x[:, 6:7]
        opt.zero_grad(); loss = masked_l1(model(x), y, v, weight); loss.backward(); opt.step(); sched.step()
        step += 1; done += 1
        if step % cfg.eval_every == 0 or step == cfg.steps:
            res = per_fire_metrics(model, data, data.val_fires(), device)
            sel = res["macro_model"][cfg.selection_metric]
            history.append({"step": step, "train_loss": loss.item(), "val_macro": sel,
                            "val_per_fire": {k: r["model"]["all"] for k, r in res["per_fire"].items()}})
            mark = ""
            if sel < best:
                best, mark = sel, "  <- best, saved"
                _save(run_dir / "best.pt", {"model": model.state_dict(), "step": step, "val_macro": sel,
                                            "metrics": res, "data_spec": spec, "split": data.split,
                                            "model_version": NOTEBOOK_MODEL_VERSION, "base": cfg.base})
            log(f"step {step:5d} | train {loss.item():.5f} | val (avg over fires) {sel:.5f} | {time.time() - t0:.0f}s{mark}")
        if step % cfg.ckpt_every == 0 or step == cfg.steps:
            _save(latest, {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                           "gen_state": gen.get_state(), "step": step, "history": history, "best": best,
                           "data_spec": spec, "config": cfg.__dict__})
    _save(run_dir / "final.pt", {"model": model.state_dict(), "step": step, "history": history,
                                 "data_spec": spec, "base": cfg.base})
    return {"finished": True, "step": step, "best_val_macro": best}


def load_best(run_dir: Path, device="cpu", expected_spec: str | None = None) -> tuple:
    ck = torch.load(Path(run_dir) / "best.pt", map_location=device, weights_only=False)
    if expected_spec is not None and ck["data_spec"] != expected_spec:
        raise RuntimeError("best.pt was trained on a different data/split/settings fingerprint")
    model = TinyUNet(base=ck.get("base", 24)).to(device); model.load_state_dict(ck["model"]); model.eval()
    return model, ck
