"""Builds Anvil_Walkthrough.ipynb. Edit the cells here, then run: python build_notebook.py"""

import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# ---------------------------------------------------------------------------
md(r"""
# Anvil Terrain: train a model from scratch

In this notebook you build and train a small image model **from scratch** on real satellite
images of a wildfire, using free Google Colab.

Here's the task. You give the model:
- a **before** image of a landscape (Sentinel-2, 6 color bands), and
- an **outline** of where a fire burns (the "scenario"),

and it tries to produce the **after** image: what that landscape looked like about four weeks
after the fire was contained (the date of the real after image it learns from).
This kind of task is called **conditional synthesis**: the model generates a picture *given* a
condition (here, the burn outline).

You'll go step by step:

| Step | What you do | What you learn |
|---|---|---|
| 1 | Set up Colab and Google Drive | Where files and checkpoints live |
| 2 | Download a small (5 km) real before/after pilot pair, no account needed | What the data actually is |
| 3 | Inspect the pair | What "burned" looks like to a satellite |
| 4 | Download the 20 km training area, cut tiles, score a "copy the input" baseline | The bar a model has to beat |
| 5 | Build a tiny U-Net with random weights | What a neural network is made of |
| 6 | Predict what **one** training step will do, then run it | What training actually changes |
| 7 | Overfit **one** tile | The standard sanity check |
| 8 | Train on many tiles, with checkpoints you can resume | Real training on a free GPU that can disconnect |
| 9 | Compare early vs. late outputs | What the model learns over time |
| 10 | Conditional synthesis on a fire the model has never seen, using an official perimeter | Whether it learned something general |

**Important:** everything the model outputs is a **synthetic picture**, not a forecast. The
model sees terrain (elevation, slope, which way slopes face) but not wind, fuel or weather.
Generated images are labeled as synthetic.

**Before you start:** go to *Runtime → Change runtime type* and choose a **T4 GPU**. The
notebook still runs on CPU, just slowly.
""")

md(r"""
## Step 1 · Set up Colab
Run the helper cell and the setup cell below. When Colab asks, connect Google Drive so your images and training checkpoints are saved in My Drive/anvil_colab. The satellite-data helper is included here.
""")

# The data helper is bundled into the notebook (Codex's layout), so Owen's Drive copy is self-contained.
code("%%writefile anvil_data.py\n" + open("anvil_data.py").read())

code(r"""
import os, sys, json, time, math, random
from pathlib import Path

# Test mode is only used to check this notebook automatically with synthetic data.
# Leave it off: in Colab it is always off.
TEST_MODE = os.environ.get("ANVIL_TEST_MODE") == "1"

try:
    from google.colab import drive  # only exists inside Colab
    drive.mount("/content/drive")
    PROJECT_DIR = Path("/content/drive/MyDrive/anvil_colab")
    IN_COLAB = True
except ImportError:
    PROJECT_DIR = Path(os.environ.get("ANVIL_PROJECT_DIR", "anvil_colab_local"))
    IN_COLAB = False

PROJECT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = PROJECT_DIR / "data"; DATA_DIR.mkdir(exist_ok=True)
RUN_DIR = PROJECT_DIR / "runs" / os.environ.get("ANVIL_RUN_NAME", "unet_terrain_v3"); RUN_DIR.mkdir(parents=True, exist_ok=True)

if IN_COLAB and not TEST_MODE:
    get_ipython().run_line_magic("pip", "install -q pystac-client rasterio")

sys.path.insert(0, str(Path.cwd()))   # anvil_data.py was written here by the cell above
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import importlib, anvil_data as ad
ad = importlib.reload(ad)   # pick up a rewritten helper even if this session imported an older one

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Project folder:", PROJECT_DIR)
print("Device:", device, "| test mode:", TEST_MODE)
if device.type == "cpu" and IN_COLAB:
    print("No GPU. Training will be slow. Runtime -> Change runtime type -> T4 GPU, then rerun.")
""")

md(r"""
### Settings

These numbers control how long things run. The defaults suit a free Colab T4 GPU: the
overfit exercise takes about a minute and full training around 20–40 minutes. These are
estimates; your timing will vary.
""")

code(r"""
SEED = 0
TILE = 128                 # tile size in pixels (128 px x 10 m = 1.28 km)
BATCH = 16
LR = 1e-3                  # learning rate: how big each training step is
OVERFIT_STEPS = 300
TRAIN_STEPS = 2000
BASE = 24                  # network width (channels in the first layer)
BURN_WEIGHT = 3.0          # errors inside the burn count 3x during training (scoring stays unweighted)
MODEL_VERSION = "terrain-v3"   # v3: direction-safe augmentation   # inputs + architecture; checkpoints from other versions are refused
CKPT_EVERY = 250           # save progress every N steps
LOG_EVERY = 50
EARLY_STEP = 200           # we keep a copy of the model at this step to compare later
SESSION_STEP_LIMIT = None  # used only to simulate a disconnect when testing
PILOT_M, TRAIN_AREA_M, EVAL_AREA_M = 5120, 20480, 20480   # square sizes in meters
SOURCE = "earth_search"    # real Sentinel-2 imagery; cached separately from test data
VAL_FRAC = 0.2             # share of the training area held out for validation

if TEST_MODE:              # tiny numbers so the automatic check runs in minutes on a CPU
    TILE, BATCH, OVERFIT_STEPS, TRAIN_STEPS = 64, 4, 150, 40
    CKPT_EVERY, LOG_EVERY, EARLY_STEP = 10, 10, 10
    PILOT_M, TRAIN_AREA_M, EVAL_AREA_M = 1280, 2560, 2560
    SOURCE = "synthetic"
    if os.environ.get("ANVIL_TEST_EMPTY_VAL") == "1":
        VAL_FRAC = 0.0     # used only to test the empty-validation guard
    SESSION_STEP_LIMIT = int(os.environ["ANVIL_SESSION_STEP_LIMIT"]) if os.environ.get("ANVIL_SESSION_STEP_LIMIT") else None

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
seed_everything(SEED)
""")

# ---------------------------------------------------------------------------
md(r"""
## Step 2: Download a real before/after pair (no account)

The images come from **Sentinel-2**, a pair of European satellites that photograph every place
on Earth about every 5 days at 10 m per pixel. The images are free on Amazon's Open Data
program, and **Element 84 Earth Search** is a free catalog for finding them. You don't need an
account or a key.

The first fire is **Pine Gulch** (north of Grand Junction, Colorado, July 31 – September 23, 2020):
- **Before:** October 12, 2019, the same time of year one year earlier, so seasons match.
- **After:** October 21, 2020, about four weeks after the fire was contained.

`anvil_data.py` downloads only the small window you ask for, converts the raw numbers into
**reflectance** (the fraction of sunlight a surface reflects, 0 to 1), and marks pixels that are
cloud, cloud shadow, snow or missing as **invalid**, so we never train on them.

Here we download only a **small pilot** (5 km × 5 km) to look at closely. The bigger training
area comes later, in Step 4, so a slow download can't hold up your inspection.

Downloads are saved to Drive, so rerunning doesn't download again. A saved download is reused
only if it came from the same source (real or test data), with the same scenes and settings;
otherwise it's set aside and downloaded fresh.
""")

code(r"""
def get_pair(fire_key, size_m, center=None):
    spec = ad.cache_spec(fire_key, size_m, SOURCE, center=center)
    if SOURCE == "synthetic":
        fetch = lambda sp: make_synthetic_pair(fire_key, size_m, center)
    else:
        def fetch(sp):
            print(f"Downloading {fire_key} ({size_m/1000:.1f} km square)... this can take a few minutes")
            return ad.fetch_pair(fire_key, size_m, center=center)
    pair = ad.load_or_fetch(DATA_DIR, spec, fetch)
    png = Path(pair["manifest"]["cache_path"]).with_suffix(".png")
    if not png.exists():
        ad.preview_png(pair, png)
    grid = pair["manifest"]["grid"]
    terrain_fetch = synthetic_terrain if SOURCE == "synthetic" else None
    pair["terrain"] = ad.load_or_fetch_terrain(DATA_DIR / SOURCE, grid, terrain_fetch)
    return pair

if TEST_MODE:
    # Synthetic stand-in used ONLY by the automatic test. It is not satellite data, and it is
    # cached in its own folder (data/synthetic) so it can never be mistaken for real imagery.
    import zlib
    SYN_CENTERS = {"pine_gulch_2020": (39.336, -108.526), "synthetic_unseen_fire": (40.6, -105.6)}
    def synthetic_burn(n):  # the synthetic fire's footprint, in pixel units: (col, row, radius)
        return 0.45 * n, 0.5 * n, np.sqrt(0.08) * n
    def make_synthetic_pair(fire_key, size_m, center=None):
        rng = np.random.default_rng(zlib.crc32(fire_key.encode()))
        lat, lon = center or SYN_CENTERS[fire_key]
        grid = ad.make_grid(lat, lon, size_m)
        n = int(size_m // 10)
        yy, xx = np.mgrid[0:n, 0:n] / n
        tex = 0.5 + 0.5 * np.sin(xx * 25 + rng.uniform(0, 6)) * np.cos(yy * 19)
        base = np.array([0.04, 0.06, 0.07, 0.30, 0.20, 0.12])[:, None, None]
        pre = (base * (0.8 + 0.4 * tex)).astype(np.float32)
        c0, r0, rad = synthetic_burn(n)
        burn = (xx * n - c0) ** 2 + (yy * n - r0) ** 2 < rad ** 2
        post = pre * (0.97 + 0.03 * rng.standard_normal(pre.shape)).astype(np.float32)
        post[3][burn] *= 0.45; post[5][burn] *= 1.8; post[2][burn] *= 0.85
        valid = np.ones((n, n), bool); valid[:8, :8] = False
        outline, dnbr = ad.burn_outline(pre, post, valid)
        scl = np.full((n, n), 4, np.uint8)
        man = {"fire": fire_key, "role": "synthetic", "notes": "SYNTHETIC TEST DATA",
               "pre": {"id": "synthetic_pre"}, "post": {"id": "synthetic_post"},
               "status": "synthetic_test_data", "both_valid_fraction": float(valid.mean()),
               "outline_fraction": float(outline.mean()), "grid": grid}
        return {"pre": pre, "post": post.astype(np.float32), "pre_scl": scl, "post_scl": scl,
                "valid": valid, "outline": outline, "dnbr": dnbr, "manifest": man}
    def synthetic_terrain(grid):
        # Smooth made-up hills, standing in for the real elevation model in the test.
        n = grid["width"]; yy, xx = np.mgrid[0:n, 0:n] * grid["res"]
        elev = 1800 + 120 * np.sin(xx / 900.0) + 80 * np.cos(yy / 700.0)
        return ad.terrain_from_elevation(elev, grid["res"]) | {"source_ids": ["synthetic"]}
    def write_synthetic_perimeter(fire_key, size_m):
        # Stands in for an official perimeter: built from the synthetic fire's known footprint,
        # not from its after-image pixels, exactly like a real perimeter file would be.
        from pyproj import Transformer
        lat, lon = SYN_CENTERS[fire_key]
        g = ad.make_grid(lat, lon, size_m); n = g["width"]; tr = g["transform"]
        c0, r0, rad = synthetic_burn(n)
        t = Transformer.from_crs(f"EPSG:{g['epsg']}", "EPSG:4326", always_xy=True)
        ring = [list(t.transform(tr[2] + (c0 + rad * np.cos(a)) * 10, tr[5] - (r0 + rad * np.sin(a)) * 10))
                for a in np.linspace(0, 2 * np.pi, 129)]
        gj = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"source": "synthetic test"},
              "geometry": {"type": "Polygon", "coordinates": [ring]}}]}
        PERIM_DIR.mkdir(parents=True, exist_ok=True)
        (PERIM_DIR / f"{fire_key}.geojson").write_text(json.dumps(gj))

PERIM_DIR = PROJECT_DIR / "perimeters"
pilot = get_pair("pine_gulch_2020", PILOT_M)

m = pilot["manifest"]
print("Before scene:", m["pre"]["id"])
print("After scene: ", m["post"]["id"])
print(f"Valid in both: {m['both_valid_fraction']:.1%} | inside burn outline: {m['outline_fraction']:.1%}")
print("Status:", m["status"], "(becomes 'verified' only after you complete the checks in Step 3)")
""")

# ---------------------------------------------------------------------------
md(r"""
## Step 3: Inspect the pair

Before training anything, **look at the data**. Most problems in projects like this are data
problems, not model problems.

- **RGB** is roughly what your eye would see.
- **SWIR false color** uses shortwave infrared light. Healthy plants look green; fresh burn
  scars look dark red-brown. Burns are much easier to see this way.
- **dNBR** ("difference in Normalized Burn Ratio") measures how much the vegetation signal
  dropped between before and after. Above about 0.1 usually means burned.
- **Burn outline** is a smoothed shape of the burned area at about 100 m detail, similar to
  a mapped fire perimeter. This is the "scenario" we give the model. Being *inside* the outline
  is not the same as being burned: the outline includes unburned patches, so "% of a tile inside
  the outline" means outline (perimeter) membership, not the share of pixels that burned.
- **SCL** is the satellite processor's own label for every pixel (vegetation, cloud, shadow…).

> **Your turn.** Before you scroll down, answer:
> 1. Where did the fire burn? Is the outline in the right place?
> 2. Do roads and ridgelines line up between before and after?
> 3. Is there smoke, haze, snow or cloud anywhere?
> 4. Outside the burn, does the landscape look about the same in both years?
""")

code(r"""
def show_pair(pair, title=""):
    fig, ax = plt.subplots(2, 3, figsize=(15, 10))
    ax[0,0].imshow(ad.rgb(pair["pre"]));  ax[0,0].set_title("BEFORE (RGB)")
    ax[0,1].imshow(ad.rgb(pair["post"])); ax[0,1].set_title("AFTER (RGB), real")
    ax[0,2].imshow(ad.swir_false_color(pair["post"])); ax[0,2].set_title("AFTER (SWIR false color)")
    im = ax[1,0].imshow(np.where(pair["valid"], pair["dnbr"], np.nan), cmap="RdYlGn_r", vmin=-0.3, vmax=0.9)
    ax[1,0].set_title("dNBR: red = vegetation lost"); fig.colorbar(im, ax=ax[1,0], fraction=0.046)
    ax[1,1].imshow(ad.rgb(pair["post"])); ax[1,1].contour(pair["outline"], levels=[0.5], colors="yellow")
    ax[1,1].set_title("Burn outline (yellow)")
    ax[1,2].imshow(pair["post_scl"], cmap="tab20", vmin=0, vmax=11, interpolation="nearest")
    ax[1,2].set_title("SCL labels, after image")
    for a in ax.flat: a.set_xticks([]); a.set_yticks([])
    fig.suptitle(title); plt.tight_layout(); plt.show()

show_pair(pilot, "Pine Gulch pilot area (5 km)")

inside = pilot["outline"].astype(bool)
vals, counts = np.unique(pilot["post_scl"][inside], return_counts=True)
print("What the satellite's own labels say INSIDE the burn (after image):")
for v, c in zip(vals, counts):
    print(f"  {ad.SCL_NAMES.get(int(v), v):22s} {c / inside.sum():6.1%}")
print("If 'dark area' or 'cloud shadow' is large here, burned ground is being mislabeled and masked.")
""")

md(r"""
### Record your checks

When you've looked carefully, fill these in. This is what turns the download from "fetched"
into "verified". Write your own observations; there's no automatic answer.
""")

code(r"""
MY_CHECKS = {
    "pre/post RGB look aligned (roads, ridgelines)": None,          # True / False
    "no smoke, haze, snow or cloud left in the valid area": None,
    "SCL inside the burn is not mostly 'dark area' or 'cloud shadow'": None,
    "outline matches the visible burn scar": None,
    "unburned areas show only small seasonal change": None,
}
MY_NOTES = ""

man_path = Path(pilot["manifest"]["cache_path"]).with_suffix(".json")
if all(v is True for v in MY_CHECKS.values()) and man_path.exists():
    man = json.loads(man_path.read_text())
    man["verification_checks"] = MY_CHECKS; man["status"] = "verified"; man["verified_notes"] = MY_NOTES
    man_path.write_text(json.dumps(man, indent=2)); print("Marked the pilot pair as verified.")
else:
    print("Not verified yet: fill in MY_CHECKS above with True/False after inspecting.")
""")

# ---------------------------------------------------------------------------
md(r"""
## Step 4: Download the training area, cut tiles and score the "copy the input" baseline

First we download the **training area**: 20 km × 20 km around the pilot. It's bigger, so it
can take several minutes. It's saved to Drive like the pilot.

The model works on small squares called **tiles** (128 × 128 pixels = 1.28 km). Each tile gives:
- **input:** 6 before bands + the burn outline + 4 terrain and vegetation layers (11 layers):
  elevation (relative to the tile), slope, which way the ground faces (north vs. south), and
  how green the plants were before the fire (NDVI). These help explain why some places inside a
  fire burn harder than others. None of them come from the after image.
- **target:** the 6 real after bands,
- **valid mask:** which pixels count.

We scale reflectance from 0–0.6 down to 0–1, because networks train better on numbers in a
small range.

**Train/validation split.** We hold out a **strip covering 20% of the area** as validation
tiles (chosen so it includes some burned ground) and skip one column of tiles on each side of it. Neighboring pixels look alike, so
validating on tiles right next to training tiles would make the model look better than it is.

**Baseline.** The simplest possible "model" just **copies the before image**. Any real model
has to beat it, especially inside the burn. We measure **L1 error**: the average absolute
difference between predicted and real reflectance. Lower is better.
""")

code(r"""
def to_model(b):
    return np.clip(np.nan_to_num(b, nan=0.0), 0, 0.6) / 0.6

train_area = get_pair("pine_gulch_2020", TRAIN_AREA_M)

def make_tiles(pair, tile=TILE, min_valid=0.95, val_frac=0.2, outline=None):
    # outline: the scenario mask given to the model. Defaults to the pair's own traced outline
    # (fine for training); evaluation passes an independent perimeter instead.
    pre, post = to_model(pair["pre"]), to_model(pair["post"])
    outline = (pair["outline"] if outline is None else outline).astype(np.float32)
    valid = pair["valid"].astype(np.float32)
    terr = pair["terrain"]
    elev, slope = terr["elevation"], np.clip(terr["slope_deg"] / 45.0, 0, 2)
    north, green = terr["northness"], ad.ndvi(pair["pre"])
    H, W = valid.shape
    ncols = W // tile
    # Hold out a contiguous strip of tile-columns as validation. Pick the strip whose burned
    # share is closest to the whole area's, so validation includes burned ground.
    nval = max(1, int(round(ncols * val_frac))) if val_frac > 0 else 0
    col_burn = [outline[:, c * tile:(c + 1) * tile].mean() for c in range(ncols)]
    target = float(np.mean(col_burn)) if ncols else 0.0
    val_cols = set()
    if nval:
        starts = range(0, ncols - nval + 1)
        best = min(starts, key=lambda a: abs(np.mean(col_burn[a:a + nval]) - target) - 1e-6 * (col_burn[a] > 0))
        val_cols = set(range(best, best + nval))
    gap_cols = {c for c in (min(val_cols, default=-9) - 1, max(val_cols, default=-9) + 1) if 0 <= c < ncols}
    X, Y, V, split = [], [], [], []
    for r in range(0, H - tile + 1, tile):
        for ci, c in enumerate(range(0, W - tile + 1, tile)):
            v = valid[r:r+tile, c:c+tile]
            if v.mean() < min_valid or ci in gap_cols:
                continue
            e = elev[r:r+tile, c:c+tile]
            rel_elev = np.clip((e - e.mean()) / 300.0, -3, 3)        # relative, so fires at any altitude compare
            X.append(np.concatenate([pre[:, r:r+tile, c:c+tile], outline[None, r:r+tile, c:c+tile],
                                     rel_elev[None], slope[None, r:r+tile, c:c+tile],
                                     north[None, r:r+tile, c:c+tile], green[None, r:r+tile, c:c+tile]]))
            Y.append(post[:, r:r+tile, c:c+tile]); V.append(v[None]); split.append("val" if ci in val_cols else "train")
    t = lambda a: torch.tensor(np.stack(a), dtype=torch.float32)
    X, Y, V = t(X), t(Y), t(V)
    s = np.array(split)
    return {k: (X[s == k], Y[s == k], V[s == k]) for k in ("train", "val")}

def masked_l1(pred, y, v, region=None):
    w = v if region is None else v * region
    return ((pred - y).abs() * w).sum() / (w.sum() * pred.shape[1] + 1e-8)

def copy_baseline(x):
    return x[:, :6]

def show(t):
    # tensor tile (scaled 0-1) -> RGB picture
    return ad.rgb(t[0, :6].detach().cpu().numpy() * 0.6)

def score(predict_fn, X, Y, V, batch=32):
    tot = {"all": [0.0, 0.0], "inside_burn": [0.0, 0.0], "outside_burn": [0.0, 0.0]}
    with torch.no_grad():
        for i in range(0, len(X), batch):
            x, y, v = X[i:i+batch].to(device), Y[i:i+batch].to(device), V[i:i+batch].to(device)
            p = predict_fn(x); burn = x[:, 6:7]
            for k, reg in (("all", None), ("inside_burn", burn), ("outside_burn", 1 - burn)):
                w = v if reg is None else v * reg
                tot[k][0] += float(((p - y).abs() * w).sum()); tot[k][1] += float(w.sum()) * 6
    return {k: (a / b if b else float("nan")) for k, (a, b) in tot.items()}

tiles = make_tiles(train_area, val_frac=VAL_FRAC)
# Fingerprint of training data + model version: checkpoints made with anything else are refused.
DATA_SPEC = f"{train_area['manifest']['cache_spec']['spec_hash']}|{train_area['terrain']['spec']['spec_hash']}|{MODEL_VERSION}"
Xtr, Ytr, Vtr = tiles["train"]; Xva, Yva, Vva = tiles["val"]
print(f"Training tiles: {len(Xtr)} | validation tiles: {len(Xva)}")
print(f"Share of training pixels inside the burn outline: {float(Xtr[:, 6].mean()):.1%}")
baseline_val = score(copy_baseline, Xva, Yva, Vva)
print("Copy-the-input baseline, validation L1:", {k: round(v, 4) for k, v in baseline_val.items()})
""")

# ---------------------------------------------------------------------------
md(r"""
## Step 5: Build a tiny U-Net from scratch

A **U-Net** is a common network for image-to-image tasks. It has two halves:

- **Down path (encoder):** layers of small 3×3 filters (**convolutions**) look for patterns
  such as edges, textures and vegetation. After each level the image is shrunk by half
  (**pooling**), so deeper layers see larger areas.
- **Up path (decoder):** the image is enlarged back to full size, step by step.
- **Skip connections:** each up-level also gets a copy of the matching down-level, so fine
  details (roads, field edges) aren't lost.

One design choice: the network predicts the **change**, and we add it to the before image:

`after_prediction = before + change`

So the model starts from "copy the input" and only has to learn what's different.

Every weight starts **random**; nothing is pretrained. One exception: the very last layer
starts out tiny, so the untrained model's "change" is almost zero and its output is almost
an exact copy of the before image. That way it can't make unburned ground *worse* early on;
it only has to learn where and how to change things.
""")

code(r"""
class Block(nn.Module):
    # Two 3x3 convolutions, each followed by ReLU (which keeps positives, zeroes negatives).
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
                                 nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True))
    def forward(self, x): return self.net(x)

class TinyUNet(nn.Module):
    def __init__(self, cin=11, cout=6, base=BASE):
        super().__init__()
        b = base
        self.enc1, self.enc2, self.enc3 = Block(cin, b), Block(b, 2*b), Block(2*b, 4*b)
        self.mid = Block(4*b, 8*b)
        self.up3, self.dec3 = nn.ConvTranspose2d(8*b, 4*b, 2, stride=2), Block(8*b, 4*b)
        self.up2, self.dec2 = nn.ConvTranspose2d(4*b, 2*b, 2, stride=2), Block(4*b, 2*b)
        self.up1, self.dec1 = nn.ConvTranspose2d(2*b, b, 2, stride=2), Block(2*b, b)
        self.head = nn.Conv2d(b, cout, 1)
        with torch.no_grad():                   # start as a near-copy of the input
            self.head.weight.mul_(0.01); self.head.bias.zero_()
    def forward(self, x):
        e1 = self.enc1(x)                       # full size
        e2 = self.enc2(F.max_pool2d(e1, 2))     # 1/2 size
        e3 = self.enc3(F.max_pool2d(e2, 2))     # 1/4 size
        m  = self.mid(F.max_pool2d(e3, 2))      # 1/8 size: sees the widest area
        d3 = self.dec3(torch.cat([self.up3(m), e3], 1))   # back up, with skip connections
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        change = self.head(d1)
        return x[:, :6] + change                # before + predicted change

seed_everything(SEED)
model = TinyUNet().to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"TinyUNet has {n_params:,} learnable numbers (weights), all random right now (last layer near zero).")
""")

# ---------------------------------------------------------------------------
md(r"""
## Step 6: Predict what ONE training step will do

Training repeats one small move many times:
1. Run the model on a tile and measure the **loss** (L1 error vs. the real after image).
2. Work out, for every weight, which direction would lower the loss (the **gradient**,
   computed by **backpropagation**).
3. Nudge every weight a tiny bit in that direction. The **optimizer** (Adam) does this, and
   the **learning rate** sets how big the nudge is.

We'll pick the tile with the most burned area and do exactly **one** step.

> **Your turn. Predict first, then run.** Write your answers in the cell below:
> - Will the loss go **down**, **up** or **stay the same**?
> - By a **lot** (say 50%) or a **little** (a few %)?
> - Where in the image will the output change most: inside the burn, outside, or everywhere?
""")

code(r"""
MY_PREDICTION = '''
loss direction:
size of change:
where the output changes most:
'''
""")

code(r"""
burn_share = Xtr[:, 6].mean(dim=(1, 2))
one = int(torch.argmax(burn_share))
x1, y1, v1 = Xtr[one:one+1].to(device), Ytr[one:one+1].to(device), Vtr[one:one+1].to(device)
print(f"Using training tile #{one} ({float(burn_share[one]):.0%} inside the burn outline)")

seed_everything(SEED)
model = TinyUNet().to(device)
opt = torch.optim.Adam(model.parameters(), lr=LR)

with torch.no_grad():
    out_before = model(x1)
loss_before = masked_l1(out_before, y1, v1)

opt.zero_grad()
loss = masked_l1(model(x1), y1, v1)
loss.backward()                                  # compute gradients
grad_sizes = {n: float(p.grad.norm()) for n, p in model.named_parameters() if p.grad is not None and n.endswith("weight")}
opt.step()                                       # nudge the weights

with torch.no_grad():
    out_after = model(x1)
loss_after = masked_l1(out_after, y1, v1)
print(f"Loss before the step: {float(loss_before):.5f}")
print(f"Loss after the step:  {float(loss_after):.5f}  ({100 * (float(loss_after) / float(loss_before) - 1):+.1f}%)")

moved = (out_after - out_before).abs().mean(1)[0].cpu()
burn = x1[0, 6].cpu()
print(f"Average output change inside the burn: {float(moved[burn > 0.5].mean()) if (burn > 0.5).any() else float('nan'):.6f}")
print(f"Average output change outside:         {float(moved[burn <= 0.5].mean()) if (burn <= 0.5).any() else float('nan'):.6f}")

fig, ax = plt.subplots(1, 4, figsize=(18, 4.5))
ax[0].imshow(show(x1)); ax[0].set_title("Before (input)")
ax[1].imshow(show(out_before)); ax[1].set_title("Untrained model output\n(SYNTHETIC: starts as a near-copy)")
ax[2].imshow(moved, cmap="magma"); ax[2].set_title("How much the output moved\nafter one step")
ax[3].imshow(show(y1)); ax[3].set_title("Real after (target)")
for a in ax: a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.show()

plt.figure(figsize=(10, 3)); plt.bar(range(len(grad_sizes)), list(grad_sizes.values()))
plt.xticks(range(len(grad_sizes)), [n.replace(".weight", "") for n in grad_sizes], rotation=60, fontsize=7)
plt.ylabel("gradient size"); plt.title("Which layers got the strongest push"); plt.tight_layout(); plt.show()
""")

md(r"""
**What usually happens:** the loss drops a little, not a lot. One step is a tiny nudge
across all the weights, and the output changes a little almost everywhere, because the
model doesn't yet "know" where the burn is. Compare that with your prediction. If you were
surprised, that's the useful part. Note it in `decisions.md` or your write-up.
""")

# ---------------------------------------------------------------------------
md(r"""
## Step 7: Overfit one tile

Now repeat that step a few hundred times on the **same single tile**.

This is a **sanity check**, not real training. A working model should be able to memorize
one example almost perfectly. If it can't, something is broken (the data, the loss or the
model), and it's far easier to find out now than after an hour of training.

> **Your turn.** Before running: at step 10, step 50 and the last step, what will the output
> look like? Blurry? The right colors in the wrong places? Nearly perfect?
""")

code(r"""
seed_everything(SEED)
model = TinyUNet().to(device)
opt = torch.optim.Adam(model.parameters(), lr=LR)
show_at = sorted({s for s in (0, 10, 50) if s < OVERFIT_STEPS} | {OVERFIT_STEPS})
snaps, losses = {}, []
for step in range(OVERFIT_STEPS + 1):
    if step in show_at:
        with torch.no_grad(): snaps[step] = model(x1).detach().cpu()
    if step == OVERFIT_STEPS:
        break
    opt.zero_grad(); loss = masked_l1(model(x1), y1, v1); loss.backward(); opt.step()
    losses.append(loss.item())

# losses[k] was measured BEFORE update k, so the last entry is one step stale. Judge the exercise
# on the final weights instead, using the snapshot saved after the last update.
final_tile_loss = masked_l1(snaps[OVERFIT_STEPS], y1.cpu(), v1.cpu()).item()
losses.append(final_tile_loss)          # plotted as the point at step OVERFIT_STEPS
base1 = float(masked_l1(copy_baseline(x1), y1, v1))
print(f"Copy baseline on this tile: {base1:.5f} | after {OVERFIT_STEPS} steps (final weights): {final_tile_loss:.5f}")
print("PASS: the model can memorize one tile" if final_tile_loss < 0.5 * base1 else
      "CHECK: loss didn't fall well below the baseline; look for a data or code problem")

plt.figure(figsize=(8, 3)); plt.plot(losses, label="model"); plt.axhline(base1, ls="--", c="gray", label="copy baseline")
plt.yscale("log"); plt.xlabel("step"); plt.ylabel("L1 loss"); plt.legend(); plt.title("Overfitting one tile"); plt.show()

fig, ax = plt.subplots(1, len(show_at) + 2, figsize=(4 * (len(show_at) + 2), 4))
ax[0].imshow(show(x1)); ax[0].set_title("Before")
for i, s in enumerate(show_at):
    ax[i + 1].imshow(show(snaps[s])); ax[i + 1].set_title(f"Step {s} (SYNTHETIC)")
ax[-1].imshow(show(y1)); ax[-1].set_title("Real after")
for a in ax: a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.show()
""")

md(r"""
Memorizing one tile doesn't mean the model has learned about fire. It has learned **this
tile**. The next step trains on many tiles and checks against validation tiles it never
trains on.
""")

# ---------------------------------------------------------------------------
md(r"""
## Step 8: Train on many tiles, with checkpoints you can resume

Free Colab can **disconnect** (idle timeouts, usage limits), and you'd lose all progress. To
avoid that, every few hundred steps we save a **checkpoint** to Google Drive containing
everything needed to continue exactly where we left off:
- the model's weights,
- the optimizer's internal state (Adam keeps running averages),
- the step number and the loss history,
- the **random-number state**, so the same tiles come up in the same order after resuming.

**If Colab disconnects:** reconnect, run Steps 1, 2, 4 and 5 again (fast, because the data is
saved), then rerun this cell. It finds `latest.pt` and continues.

**To start over:** change `ANVIL_RUN_NAME`, or delete the run folder in Drive.

Each step also randomly mirrors (east-west) and turns tiles 180 degrees (**augmentation**), so
the model sees more variety. Only these two are used because the terrain inputs know which way
is north: a 180-degree turn flips north-facing slopes to south-facing (the notebook updates that
input to match), but a 90-degree turn would make north into east, which no input can describe. During training we check the validation tiles every few steps.

Two training choices aimed at accuracy:
- **Burn-weighted loss:** errors inside the burn count 3 times as much, because that's where
  the interesting change is. (Scores you see are still plain, unweighted errors.)
- **Learning-rate schedule:** steps start big and shrink smoothly toward the end, so the model
  settles into a good solution instead of bouncing around it.
- **Keep the best version (early stopping):** after a while the model starts *memorizing* the
  training tiles (**overfitting**): its training error keeps falling while its validation error
  creeps back up. So every time the validation score improves, we save that version as
  `best.pt`, and that's the model we use afterward. The truly fair test is still Step 10,
  because validation tiles were used to choose this version.
""")

code(r"""
NORTHNESS = 9   # input channel holding which way the ground faces (+1 north, -1 south)

def augment(x, y, v, k, flip):
    # Only augmentations that keep "north" meaningful: a 180-degree turn (k = 2) makes
    # north-facing ground face south, so northness changes sign; an east-west mirror leaves it
    # alone. 90-degree turns are not used: they would turn north into east, which no channel holds.
    assert k in (0, 2)
    x, y, v = (torch.rot90(t, k, dims=(2, 3)) for t in (x, y, v))
    if k == 2:
        x = x.clone(); x[:, NORTHNESS] = -x[:, NORTHNESS]
    if flip:
        x, y, v = (torch.flip(t, dims=(3,)) for t in (x, y, v))   # dims 3 = columns = east-west mirror
    return x, y, v

def val_loss(model, X, Y, V, batch=32):
    model.eval(); tot = n = 0.0
    with torch.no_grad():
        for i in range(0, len(X), batch):
            x, y, v = X[i:i+batch].to(device), Y[i:i+batch].to(device), V[i:i+batch].to(device)
            w = v.sum() * 6; tot += float(masked_l1(model(x), y, v)) * float(w); n += float(w)
    model.train()
    if n == 0:   # an empty validation set must never look like a perfect score
        raise ValueError('Validation has no usable pixels. Inspect the split and cloud mask before training.')
    return tot / n

def save_ckpt(path, state):
    tmp = path.with_suffix(".tmp"); torch.save(state, tmp); os.replace(tmp, path)  # never leaves a half-written file

def train(total_steps=TRAIN_STEPS, session_limit=SESSION_STEP_LIMIT):
    seed_everything(SEED)
    model = TinyUNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=LR * 0.05)
    gen = torch.Generator().manual_seed(SEED)          # controls which tiles and augmentations come next
    step, history, best_val = 0, [], float("inf")
    latest = RUN_DIR / "latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location=device, weights_only=False)
        if ck.get("config", {}).get("data_spec") != DATA_SPEC:
            raise RuntimeError("This run folder holds a checkpoint trained on different data. "
                               "Set a new ANVIL_RUN_NAME (or delete the folder) to start a fresh run.")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        gen.set_state(ck["gen_state"].cpu())   # sampler lives on the CPU even when training on GPU
        step, history, best_val = ck["step"], ck["history"], ck.get("best_val", float("inf"))
        print(f"Resumed from step {step}")
    else:
        print("Starting a new run in", RUN_DIR)

    done_this_session, t0 = 0, time.time()
    while step < total_steps:
        if session_limit is not None and done_this_session >= session_limit:
            print(f"Simulated disconnect at step {step} (not saved since the last checkpoint)")
            return model, history, False
        idx = torch.randint(len(Xtr), (BATCH,), generator=gen)
        k = 2 * int(torch.randint(2, (1,), generator=gen)); flip = bool(torch.randint(2, (1,), generator=gen))
        x, y, v = augment(Xtr[idx], Ytr[idx], Vtr[idx], k, flip)
        x, y, v = x.to(device), y.to(device), v.to(device)
        weight = 1 + (BURN_WEIGHT - 1) * x[:, 6:7]          # count errors inside the burn more
        opt.zero_grad(); loss = masked_l1(model(x), y, v, weight); loss.backward(); opt.step(); sched.step()
        step += 1; done_this_session += 1
        if step % LOG_EVERY == 0 or step == total_steps:
            vl = val_loss(model, Xva, Yva, Vva)
            history.append({"step": step, "train_loss": loss.item(), "lr": sched.get_last_lr()[0], "val_loss": vl})
            mark = ""
            if vl < best_val:                     # new best on validation: keep this version
                best_val, mark = vl, "  <- best so far, saved"
                save_ckpt(RUN_DIR / "best.pt", {"model": model.state_dict(), "step": step, "history": list(history),
                                                "val": vl, "config": {"data_spec": DATA_SPEC}})
            print(f"step {step:5d} | train {loss.item():.5f} | val {vl:.5f} | {time.time() - t0:.0f}s{mark}")
        if step % CKPT_EVERY == 0 or step == total_steps or step == EARLY_STEP:
            state = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "gen_state": gen.get_state(),
                     "step": step, "history": history, "best_val": best_val,
                     "config": {"TILE": TILE, "BATCH": BATCH, "LR": LR, "SEED": SEED, "TRAIN_STEPS": total_steps,
                                "data_spec": DATA_SPEC}}
            if step % CKPT_EVERY == 0 or step == total_steps:
                save_ckpt(latest, state)
            if step == EARLY_STEP:
                save_ckpt(RUN_DIR / "early.pt", state)
    save_ckpt(RUN_DIR / "final.pt", {"model": model.state_dict(), "step": step, "history": history,
                                     "config": {"data_spec": DATA_SPEC}})
    return model, history, True

model, history, TRAINING_DONE = train()
if (RUN_DIR / "best.pt").exists():
    b = torch.load(RUN_DIR / "best.pt", map_location="cpu", weights_only=False)
    print(f"Best validation error {b['val']:.5f} at step {b['step']}: that version (best.pt) is used from here on.")
    print("Note: this Pine Gulch validation score also chose the checkpoint, so it is not an independent test.")
""")

code(r"""
if history:
    s = [h["step"] for h in history]
    plt.figure(figsize=(8, 3.5))
    plt.plot(s, [h["train_loss"] for h in history], label="train (one batch)")
    plt.plot(s, [h["val_loss"] for h in history], label="validation tiles")
    plt.axhline(baseline_val["all"], ls="--", c="gray", label="copy baseline (validation)")
    plt.xlabel("step"); plt.ylabel("L1"); plt.legend(); plt.title("Training progress"); plt.show()
print("Training finished." if TRAINING_DONE else "Training not finished: rerun the training cell to resume.")
""")

# ---------------------------------------------------------------------------
md(r"""
## Step 9: Compare early and late outputs

We saved a copy of the model at step `EARLY_STEP` and at the end. Here's how each does on
**validation tiles** it never trained on.

> **Your turn.** What did the model learn first? Overall color? The burn location? Fine
> texture? What still looks wrong at the end?
""")

code(r"""
def load_model(path):
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("config", {}).get("data_spec") != DATA_SPEC:
        raise RuntimeError(f"{path.name} was trained on different data; retrain in Step 8.")
    m = TinyUNet().to(device); m.load_state_dict(ck["model"]); m.eval(); return m

if not (RUN_DIR / "final.pt").exists():
    print("Finish training (Step 8) first.")
else:
    early, late = load_model(RUN_DIR / "early.pt"), load_model(RUN_DIR / "best.pt")
    final = load_model(RUN_DIR / "final.pt")
    order = torch.argsort(Xva[:, 6].mean(dim=(1, 2)), descending=True)[:3]  # most-burned validation tiles
    fig, ax = plt.subplots(len(order), 5, figsize=(20, 4 * len(order)), squeeze=False)
    with torch.no_grad():
        for r, i in enumerate(order.tolist()):
            x = Xva[i:i+1].to(device)
            panels = [(x, "Before"), (early(x), f"Early, step {EARLY_STEP} (SYNTHETIC)"),
                      (late(x), "Best version (SYNTHETIC)"), (Yva[i:i+1], "Real after (Oct 21, 2020)")]
            for c, (t, name) in enumerate(panels):
                ax[r, c].imshow(show(t)); ax[r, c].set_title(name)
            ax[r, 4].imshow((late(x).cpu() - Yva[i:i+1]).abs().mean(1)[0], cmap="magma", vmin=0, vmax=0.2)
            ax[r, 4].set_title("Best version's error (bright = wrong)")
    for a in ax.flat: a.set_xticks([]); a.set_yticks([])
    fig.suptitle("SELECTED tiles: the 3 validation tiles with the most area inside the outline (not a random sample)", fontsize=14)
    plt.tight_layout(rect=(0, 0, 1, 0.97)); plt.show()
    for name, mdl in ((f"early (step {EARLY_STEP})", early), ("best", late), ("final (last step)", final)):
        print(f"{name:20s}", {k: round(v, 4) for k, v in score(mdl, Xva, Yva, Vva).items()})
    print(f"{'copy baseline':20s}", {k: round(v, 4) for k, v in baseline_val.items()})
""")

# ---------------------------------------------------------------------------
md(r"""
## Step 10: Conditional synthesis on a fire the model has never seen

So far everything came from Pine Gulch. The real test is a **different fire**. Cameron Peak
(2020, west of Fort Collins) is reserved for this. **Run this only once you're happy with the
model.** If you keep tweaking the model while looking at these scores, it stops being a fair test.

**What exactly is being tested.** This is **conditional synthesis**: the model is *given* where
the fire burned and asked to generate what the landscape looks like afterward. It is not
predicting where a fire will spread.

**The outline must not come from the answer.** During training, the outline was traced from
each fire's own after image. For a scored test that would leak the answer, so here the outline
comes from an **official fire perimeter** (a GeoJSON file), drawn independently of the satellite
picture we score against. If no perimeter is available, this step stops instead of scoring.

To supply one, put `cameron_peak_2020.geojson` (WGS84 polygons, for example from MTBS or the
US Forest Service) in **My Drive → anvil_colab → perimeters**. The notebook also tries a free
Forest Service web service automatically; that source hasn't been verified yet.

Keep in mind when reading the results:
- **Different outline style:** official perimeters are coarser than the traced training
  outlines, and include unburned patches inside the line. That makes this test harder.
- **Different landscape:** Pine Gulch was mostly grass, sage and pinyon-juniper; Cameron Peak
  is conifer forest.
- **Different "after":** Cameron Peak was contained in December, so its after image is from the
  following summer (about 8 months after containment). It shows the landscape after a winter and
  the first season of recovery, not the immediate damage. Pine Gulch's after image is from about
  four weeks after containment: early post-fire condition, which is what Anvil was trained on.

A model that only beats the copy baseline by a little, or not at all, is an honest and
interesting result.
""")

code(r"""
UNSEEN_FIRE = "cameron_peak_2020" if not TEST_MODE else "synthetic_unseen_fire"
if TEST_MODE and os.environ.get("ANVIL_TEST_NO_PERIMETER") != "1":
    write_synthetic_perimeter(UNSEEN_FIRE, EVAL_AREA_M)

perimeter, perimeter_source = ad.load_perimeter(UNSEEN_FIRE, PERIM_DIR)
if not (RUN_DIR / "final.pt").exists():
    print("Finish training (Step 8) first.")
elif perimeter is None:
    print("Scored evaluation skipped: no independent perimeter for", UNSEEN_FIRE)
    print("Reason:", perimeter_source)
    print(f"Put {UNSEEN_FIRE}.geojson in {PERIM_DIR} and rerun this cell.")
else:
    center = ad.perimeter_center(perimeter)
    unseen = get_pair(UNSEEN_FIRE, EVAL_AREA_M, center=center)
    scenario = ad.rasterize_perimeter(perimeter, unseen["manifest"]["grid"])
    unseen.pop("outline")    # traced from the target image: removed so it can't be used here
    print(f"Scenario outline: official perimeter ({perimeter_source}), centered at {center[0]:.4f}, {center[1]:.4f}")
    print(f"Share of the area inside the perimeter: {scenario.mean():.1%}")

    view = dict(unseen, outline=scenario)   # for display only
    show_pair(view, f"Unseen fire: {UNSEEN_FIRE} (yellow = official perimeter)")

    ut = make_tiles(unseen, outline=scenario, val_frac=0.0)["train"]   # every tile is test data
    late = load_model(RUN_DIR / "best.pt")
    res_model, res_copy = score(late, *ut), score(copy_baseline, *ut)
    print(f"Unseen-fire tiles: {len(ut[0])}  |  task: conditional synthesis given the official perimeter")
    print(f"{'':14s}{'all':>10s}{'inside perim.':>15s}{'outside perim.':>16s}")
    for name, r in (("model", res_model), ("copy baseline", res_copy)):
        print(f"{name:14s}{r['all']:10.4f}{r['inside_burn']:15.4f}{r['outside_burn']:16.4f}")
    ci, cm = res_copy["inside_burn"], res_model["inside_burn"]
    if ci == ci and ci > 0:
        rel = cm / ci - 1
        print(f"Inside the perimeter, the model's error is {abs(rel):.0%} {'lower' if rel < 0 else 'higher'} than copying the input.")
    else:
        print("No tiles inside the perimeter: check the map above.")

    with torch.no_grad():
        per = torch.stack([masked_l1(late(ut[0][i:i+1].to(device)), ut[1][i:i+1].to(device), ut[2][i:i+1].to(device)).cpu()
                           for i in range(len(ut[0]))])
    picks = [("best", int(per.argmin())), ("worst", int(per.argmax()))]
    fig, ax = plt.subplots(2, 3, figsize=(13, 8.5))
    with torch.no_grad():
        for r, (lab, i) in enumerate(picks):
            x = ut[0][i:i+1].to(device)
            ax[r, 0].imshow(show(x)); ax[r, 0].contour(x[0, 6].cpu(), levels=[0.5], colors="yellow")
            ax[r, 0].set_title(f"{lab}: before + perimeter")
            ax[r, 1].imshow(show(late(x))); ax[r, 1].set_title(f"{lab}: SYNTHETIC\n(conditional on the perimeter)")
            ax[r, 2].imshow(show(ut[1][i:i+1])); ax[r, 2].set_title(f"{lab}: real after")
    for a in ax.flat: a.set_xticks([]); a.set_yticks([])
    plt.tight_layout(); plt.show()

    (RUN_DIR / "unseen_eval.json").write_text(json.dumps({
        "fire": UNSEEN_FIRE, "task": "conditional synthesis",
        "scenario_outline_source": perimeter_source, "outline_independent_of_target": True,
        "data_source": SOURCE, "tiles": len(ut[0]), "model": res_model, "copy_baseline": res_copy,
        "status": "unverified: check the map above"}, indent=2))
    print("Saved results to", RUN_DIR / "unseen_eval.json")
""")

md(r"""
## Where to go next

- **Write down what you saw** in each "Your turn" box. That's the core of your write-up on
  how training works.
- **Add a second development fire** (forested, to match Cameron Peak better) and retrain.
- **Add the adversarial loss (pix2pix)** only after this plain U-Net is solid. Compare it
  against both this model and the copy baseline.
- **Track energy use** during training (for example with CodeCarbon) for the AI-energy angle.

Every image this model produces is a synthetic visualization, conditional on the outline it's
given. It is not a prediction of what will happen to a real place.
""")

# ---------------------------------------------------------------------------
# Presentation and live demo (appended at Owen's request, 2026-11-29)
def form_code(text):
    # Colab "form" cells hide their code, so the section reads like a presentation.
    c = nbf.v4.new_code_cell(text.strip("\n"))
    c["metadata"]["cellView"] = "form"
    cells.append(c)

md(r"""
## Presentation: walk an audience through Anvil

This section turns the notebook into a short talk plus a live demo. The code is hidden; just
run the cells. Each one uses what's already in memory and the trained model saved in Step 8.

**Before presenting:** run Steps 1, 2, 4 and 5 (fast, because the data is saved in Drive).
Steps 8 and 10 are optional here: the deck uses the trained model if it exists, and the
gallery adds unseen-fire examples if Step 10 has been run.

1. **Slide deck:** click **Next** and **Back** to step through the story.
2. **Live demo:** pick a tile, then choose a scenario. You can use the traced burn outline, no
   fire, or **draw your own fire** with the sliders. Anvil generates the after-image live. The demo
   opens on a **selected** tile (the partly outlined tile where Anvil does best), labeled as such.
3. **Selected examples:** hand-picked best cases, where Anvil beat simply copying the before image
   by the most. They are not typical; the averages are on the baseline slide.

Everything Anvil generates is labeled **SYNTHETIC**. It's a visualization conditional on the
outline it's given, not a forecast.

**Scientific notes for the presenter**
- **What the scores mean.** The demo model's 0.0340 overall error is on **Pine Gulch validation
  tiles that also chose the checkpoint**, so it is not an independent test. The independent test is
  Cameron Peak (Step 10), which stays reserved.
- **Outline, not burn map.** "Inside the outline" is membership in a smoothed outline (about 100 m),
  not the share of pixels that burned.
- **Which "after".** Pine Gulch's after image is about four weeks after containment (early post-fire).
  Cameron Peak's is from the following summer, which shows a winter and first-season recovery, not
  immediate damage.
- **Separate five-fire pilot.** A different experiment, a multi-fire U-Net trained for a fixed 50
  updates with leave-one-fire-out folds, used five *other* fires; Pine Gulch is not among them. On
  five new 2.56 km sites, equal-fire mean six-band reflectance MAE / dNBR MAE was: copy 0.02906 /
  0.21635; **regional median 0.02592 / 0.16376**; vegetation-stratified 0.02599 / 0.16389;
  multi-fire U-Net 0.02755 / 0.19320. So a simple regional median beat that U-Net there. These
  numbers are not comparable with the Pine Gulch 0.0340.
""")

form_code(r"""
#@title Slide deck (run, then click Next / Back)
import ipywidgets as W
from IPython.display import display, clear_output

def _load_ckpt(name):
    p = RUN_DIR / name
    if not p.exists():
        return None, None
    ck = torch.load(p, map_location=device, weights_only=False)
    if ck.get("config", {}).get("data_spec") != DATA_SPEC:
        print(f"Ignoring {name}: it was trained on different data.")
        return None, None
    m = TinyUNet().to(device); m.load_state_dict(ck["model"]); m.eval()
    return m, ck

DEMO_MODEL, DEMO_CK = _load_ckpt("best.pt"); DEMO_NAME = "best model"
if DEMO_MODEL is None:
    DEMO_MODEL, DEMO_CK = _load_ckpt("latest.pt"); DEMO_NAME = "latest checkpoint (training not finished)"
EARLY_MODEL, _ = _load_ckpt("early.pt")
FULL_HISTORY = ((_load_ckpt("final.pt")[1] or _load_ckpt("latest.pt")[1] or {}).get("history")) if DEMO_MODEL is not None else None
print("Demo model:", DEMO_NAME if DEMO_MODEL is not None else "none yet. Run Step 8 to train one.")
DEMO_VAL = score(DEMO_MODEL, Xva, Yva, Vva) if DEMO_MODEL is not None else None

def _off(ax):
    for a in np.atleast_1d(ax).ravel():
        a.set_xticks([]); a.set_yticks([])

def _head(fig, title, sub=None):
    fig.suptitle(title, fontsize=20, fontweight="bold", x=0.02, ha="left")
    if sub:
        # placed a fixed distance below the title, so it never overlaps on short figures
        fig.text(0.02, 0.98 - 0.42 / fig.get_figheight(), sub, fontsize=12.5, color="0.35", ha="left", va="top")

def _blank(fig):
    # Figures with no axes are not displayed inline, so text-only slides get an invisible one.
    a = fig.add_axes([0, 0, 1, 1]); a.axis("off"); return a

def _needs_model():
    fig = plt.figure(figsize=(14, 3)); _blank(fig)
    fig.text(0.5, 0.5, "This slide needs a trained model: run Step 8 first.", ha="center", va="center", fontsize=16); plt.show()

def slide_question():
    fig, ax = plt.subplots(1, 2, figsize=(14, 6.4))
    ax[0].imshow(ad.rgb(pilot["pre"])); ax[0].set_title("Before: October 2019", fontsize=14)
    ax[1].imshow(ad.rgb(pilot["post"])); ax[1].set_title("After: Oct 21, 2020, about 4 weeks after containment", fontsize=14)
    _off(ax); _head(fig, "Can a model learn what a burned landscape looks like?",
                    "Real Sentinel-2 satellite images, 10 m per pixel, about 5 km across")
    plt.tight_layout(rect=(0, 0, 1, 0.87)); plt.show()

def slide_seeing_fire():
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.6))
    ax[0].imshow(ad.swir_false_color(pilot["pre"])); ax[0].set_title("Before, infrared view", fontsize=13)
    ax[1].imshow(ad.swir_false_color(pilot["post"])); ax[1].set_title("After, infrared view", fontsize=13)
    im = ax[2].imshow(np.where(pilot["valid"], pilot["dnbr"], np.nan), cmap="RdYlGn_r", vmin=-0.3, vmax=0.9)
    ax[2].set_title("Burn-index drop (dNBR): red = larger drop", fontsize=13); fig.colorbar(im, ax=ax[2], fraction=0.046)
    _off(ax); _head(fig, "Infrared light makes the burn obvious",
                    "Healthy plants reflect near-infrared; burned ground reflects shortwave infrared")
    plt.tight_layout(rect=(0, 0, 1, 0.86)); plt.show()

def slide_task():
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.6))
    ax[0].imshow(ad.rgb(pilot["pre"])); ax[0].set_title("Input 1: the before image", fontsize=13)
    ax[1].imshow(ad.rgb(pilot["pre"])); ax[1].contour(pilot["outline"], levels=[0.5], colors="yellow", linewidths=2)
    ax[1].set_title("Input 2: burn outline (inside or outside)\n(+ elevation, slope, aspect, pre-fire greenness)", fontsize=13)
    ax[2].imshow(ad.rgb(pilot["post"])); ax[2].set_title("Target: real image about 4 weeks\nafter containment", fontsize=13)
    _off(ax); _head(fig, "The task: conditional synthesis",
                    "Anvil is told which pixels are INSIDE the outline and learns what that ground looked like weeks later")
    plt.tight_layout(rect=(0, 0, 1, 0.86)); plt.show()

def slide_model():
    fig, ax = plt.subplots(figsize=(14, 6)); ax.set_xlim(0, 14); ax.set_ylim(0, 6); ax.axis("off")
    levels = [("128 px", 1.0, 4.6, 1.2), ("64 px", 2.6, 3.4, 1.0), ("32 px", 4.2, 2.3, 0.8), ("16 px", 6.2, 1.2, 0.6)]
    for name, xx, yy, h in levels:
        ax.add_patch(plt.Rectangle((xx, yy), 1.1, h, color="#4c72b0", alpha=0.8)); ax.text(xx + 0.55, yy - 0.3, name, ha="center")
    for name, xx, yy, h in levels[:-1][::-1]:
        x2 = 12.0 - (xx - 1.0)
        ax.add_patch(plt.Rectangle((x2, yy), 1.1, h, color="#dd8452", alpha=0.8)); ax.text(x2 + 0.55, yy - 0.3, name, ha="center")
        ax.annotate("", xy=(x2, yy + h / 2), xytext=(xx + 1.1, yy + h / 2), arrowprops=dict(arrowstyle="->", color="0.5", ls="--"))
    ax.text(1.6, 5.9, "Shrink: see wide patterns", ha="center", fontsize=12, color="#4c72b0")
    ax.text(12.5, 5.9, "Rebuild: full-size output", ha="center", fontsize=12, color="#dd8452")
    ax.text(7.0, 3.3, "dashed arrows = skip connections\n(keep fine detail like roads)", ha="center", va="center", fontsize=11, color="0.4",
            bbox=dict(facecolor="white", edgecolor="none", pad=4))
    n = sum(p.numel() for p in TinyUNet().parameters())
    ax.text(7.0, 0.3, f"{n:,} weights, all starting random and learned from scratch", ha="center", fontsize=13, fontweight="bold")
    _head(fig, "The model: a small U-Net, built from scratch",
          "Inputs: before image, burn outline, terrain and greenness. Output = before image + predicted change")
    plt.show()

def slide_baseline():
    fig, ax = plt.subplots(figsize=(12, 5.4))
    keys, labels = ["inside_burn", "outside_burn"], ["Inside the outline", "Outside the outline"]
    xs = np.arange(2); ax.bar(xs - 0.18, [baseline_val[k] for k in keys], 0.36, label="Copy the before image", color="0.65")
    if DEMO_VAL is not None:
        ax.bar(xs + 0.18, [DEMO_VAL[k] for k in keys], 0.36, label=f"Anvil ({DEMO_NAME})", color="#4c72b0")
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=13); ax.set_ylabel("Average error (lower is better)")
    ax.legend(fontsize=12); ax.spines[["top", "right"]].set_visible(False)
    if DEMO_VAL is not None:
        ax.text(0.5, 0.97, f"Overall error: Anvil {DEMO_VAL['all']:.4f} vs copying {baseline_val['all']:.4f}\n"
                "(not an independent test; Cameron Peak is held out for that)",
                transform=ax.transAxes, ha="center", va="top", fontsize=12)
    _head(fig, "The bar to beat: just copy the before image",
          "Pine Gulch validation tiles: never trained on, but also used to choose the checkpoint")
    plt.tight_layout(rect=(0, 0, 1, 0.86)); plt.show()

def slide_training():
    if not FULL_HISTORY:
        return _needs_model()
    h = FULL_HISTORY; s = [r["step"] for r in h]
    fig, ax = plt.subplots(figsize=(12, 5.4))
    ax.plot(s, [r["val_loss"] for r in h], lw=2.5, label="Anvil on validation tiles", color="#4c72b0")
    ax.axhline(baseline_val["all"], ls="--", color="0.5", label="Copy the before image")
    if DEMO_CK and "step" in DEMO_CK:
        ax.axvline(DEMO_CK["step"], color="#dd8452", lw=1.5, label=f"Best version kept (step {DEMO_CK['step']}, chosen on validation)")
    ax.set_xlabel("Training step"); ax.set_ylabel("Error (lower is better)"); ax.legend(fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    _head(fig, "Training: thousands of small nudges", "Each step shows the model 16 tiles and nudges every weight to reduce the error")
    plt.tight_layout(rect=(0, 0, 1, 0.86)); plt.show()

def _most_burned_val():
    return int(torch.argmax(Xva[:, 6].mean(dim=(1, 2))))

def _edge_val():
    # a validation tile that is only partly burned (so the fire edge is visible) and where
    # Anvil beats copying by the most inside the burn; falls back to the most half-burned tile
    share = Xva[:, 6].mean(dim=(1, 2))
    fallback = int(torch.argmin((share - 0.5).abs()))
    picks = [i for i in range(len(Xva)) if 0.2 <= float(share[i]) <= 0.8]
    if DEMO_MODEL is None or not picks:
        return fallback
    best, best_gain = fallback, -1e9
    with torch.no_grad():
        for i in picks:
            x, y, v = Xva[i:i+1].to(device), Yva[i:i+1].to(device), Vva[i:i+1].to(device); b = x[:, 6:7]
            c = float(masked_l1(copy_baseline(x), y, v, b))
            if c > 0:
                gain = 1 - float(masked_l1(DEMO_MODEL(x), y, v, b)) / c
                if gain > best_gain:
                    best, best_gain = i, gain
    return best

def _show_scenario(ax, x, mask):
    # before image with the scenario drawn as a see-through yellow fill plus its edge
    m = mask.float().cpu().numpy()
    ax.imshow(show(x))
    ax.imshow(np.dstack([np.ones_like(m), np.ones_like(m) * 0.85, np.zeros_like(m), 0.28 * m]))
    if 0 < m.mean() < 1:
        ax.contour(m, levels=[0.5], colors="yellow", linewidths=2)
    return f"{100 * m.mean():.0f}% of tile inside outline"

def slide_early_late():
    if DEMO_MODEL is None:
        return _needs_model()
    i = _most_burned_val(); x = Xva[i:i+1].to(device)
    panels = [(x, "Before")]
    with torch.no_grad():
        if EARLY_MODEL is not None:
            panels.append((EARLY_MODEL(x), f"Early in training (step {EARLY_STEP})\nSYNTHETIC"))
        panels.append((DEMO_MODEL(x), "After training\nSYNTHETIC"))
    panels.append((Yva[i:i+1], "Real after\n(Oct 21, 2020)"))
    fig, ax = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 5))
    for a, (t, name) in zip(ax, panels):
        a.imshow(show(t)); a.set_title(name, fontsize=12)
    _off(ax); _head(fig, "What the model learns over time",
                    f"SELECTED validation tile #{i} (the one most inside the outline); never trained on")
    plt.tight_layout(rect=(0, 0, 1, 0.84)); plt.show()

def slide_limits():
    fig = plt.figure(figsize=(14, 6)); _blank(fig)
    lines = ["Every Anvil image is SYNTHETIC: a visualization, not a forecast.",
             "It is conditional: someone has to say where the fire burns.",
             "It sees the terrain (elevation, slope, which way slopes face) but not wind, fuel or weather.",
             "Trained on one fire so far (Pine Gulch: grass, sage, pinyon-juniper).",
             "Its 'after' is about 4 weeks after containment: early post-fire, not later recovery.",
             "Scores are on Pine Gulch validation tiles, which also chose the checkpoint."]
    ev = RUN_DIR / "unseen_eval.json"
    if ev.exists():
        r = json.loads(ev.read_text()); m, c = r["model"]["inside_burn"], r["copy_baseline"]["inside_burn"]
        lines.append(f"Unseen fire ({r['fire']}): error inside the perimeter {m:.4f} vs {c:.4f} for copying.")
    else:
        lines.append("Not yet tested on a fire it has never seen (Step 10).")
    for k, t in enumerate(lines):
        fig.text(0.04, 0.80 - k * 0.105, "•  " + t, fontsize=14.5)
    _head(fig, "What Anvil can and can't do")
    plt.show()

def slide_demo_next():
    fig = plt.figure(figsize=(14, 3.5)); _blank(fig)
    fig.text(0.5, 0.55, "Live demo: scroll down, pick a tile, and draw your own fire", ha="center", fontsize=20, fontweight="bold")
    fig.text(0.5, 0.3, "Then: selected examples (best cases)", ha="center", fontsize=14, color="0.35"); plt.show()

SLIDES = [slide_question, slide_seeing_fire, slide_task, slide_model, slide_baseline,
          slide_training, slide_early_late, slide_limits, slide_demo_next]

_deck_out = W.Output(); _pos = {"i": 0}
_back, _next = W.Button(description="◀ Back"), W.Button(description="Next ▶", button_style="primary")
_label = W.Label()
def _go(i):
    _pos["i"] = max(0, min(len(SLIDES) - 1, i)); _label.value = f"  Slide {_pos['i'] + 1} of {len(SLIDES)}"
    with _deck_out:
        clear_output(wait=True); SLIDES[_pos["i"]]()
_back.on_click(lambda b: _go(_pos["i"] - 1)); _next.on_click(lambda b: _go(_pos["i"] + 1))
display(W.HBox([_back, _next, _label]), _deck_out); _go(0)
if TEST_MODE:      # the automatic test draws every slide so it can check them
    for f in SLIDES:
        f()
""")

form_code(r"""
#@title Live demo: pick a tile and draw your own fire
def live_demo(tile=0, scenario="Traced burn outline", center_x=0.5, center_y=0.5, radius=0.3):
    if DEMO_MODEL is None:
        return _needs_model()
    x = Xva[tile:tile+1].clone(); H = x.shape[-1]
    if scenario == "No fire":
        x[:, 6] = 0
    elif scenario == "Draw your own fire":
        yy, xx = torch.meshgrid(torch.arange(H), torch.arange(H), indexing="ij")
        x[:, 6] = (((xx - center_x * H) ** 2 + (yy - center_y * H) ** 2) < (radius * H) ** 2).float()
    with torch.no_grad():
        out = DEMO_MODEL(x.to(device)).cpu()
    change = (out[0, :6] - x[0, :6]).abs().mean(0)
    fig, ax = plt.subplots(1, 4, figsize=(18, 5))
    share = _show_scenario(ax[0], x, x[0, 6])
    ax[0].set_title(f"Before + outline scenario (yellow)\n{share} (membership, not % burned)", fontsize=12)
    ax[1].imshow(show(out)); ax[1].set_title("Anvil's after image\nSYNTHETIC", fontsize=13)
    ax[2].imshow(change, cmap="magma", vmin=0, vmax=max(0.02, float(change.quantile(0.99))))
    ax[2].set_title("Where Anvil changed the image\n(brighter = bigger change)", fontsize=13)
    ax[3].imshow(show(Yva[tile:tile+1]))
    ax[3].set_title("Real after (Oct 21, 2020)" + ("" if scenario == "Traced burn outline" else "\n(real fire, not your scenario)"), fontsize=13)
    fig.suptitle(f"Pine Gulch validation tile #{tile}" + ("  —  SELECTED example: the partly outlined tile where Anvil does best"
                 if tile == _DEMO_PICK else ""), fontsize=13, fontweight="bold" if tile == _DEMO_PICK else "normal")
    _off(ax); plt.tight_layout(rect=(0, 0, 1, 0.9)); plt.show()

_DEMO_PICK = _edge_val()
_ui = dict(
    tile=W.IntSlider(value=_DEMO_PICK, min=0, max=len(Xva) - 1, description="Tile"),
    scenario=W.Dropdown(options=["Traced burn outline", "No fire", "Draw your own fire"], description="Scenario"),
    center_x=W.FloatSlider(value=0.5, min=0, max=1, step=0.05, description="Fire x"),
    center_y=W.FloatSlider(value=0.5, min=0, max=1, step=0.05, description="Fire y"),
    radius=W.FloatSlider(value=0.3, min=0.05, max=0.7, step=0.05, description="Fire size"))
display(W.VBox([W.HBox([_ui["tile"], _ui["scenario"]]), W.HBox([_ui["center_x"], _ui["center_y"], _ui["radius"]])]),
        W.interactive_output(live_demo, _ui))
if TEST_MODE:
    for sc in ("Traced burn outline", "No fire", "Draw your own fire"):
        live_demo(_most_burned_val(), sc, 0.3, 0.6, 0.25)
""")

form_code(r"""
#@title Selected examples (hand-picked best cases)
def best_tiles(X, Y, V, k, min_burn=0.2):
    rows = []
    with torch.no_grad():
        for i in range(len(X)):
            x, y, v = X[i:i+1].to(device), Y[i:i+1].to(device), V[i:i+1].to(device); b = x[:, 6:7]
            if float(b.mean()) < min_burn:
                continue
            m = float(masked_l1(DEMO_MODEL(x), y, v, b)); c = float(masked_l1(copy_baseline(x), y, v, b))
            if c > 0:
                rows.append((1 - m / c, i))
    return sorted(rows, reverse=True)[:k]

def gallery(k=4):
    if DEMO_MODEL is None:
        return _needs_model()
    groups = [("Pine Gulch validation tile", Xva, Yva, Vva, best_tiles(Xva, Yva, Vva, k))]
    if "ut" in globals():          # unseen fire from Step 10, if it was run
        groups.append(("Unseen fire tile", ut[0], ut[1], ut[2], best_tiles(*ut, 2)))
    picks = [(g, X, Y, imp, i) for g, X, Y, V, rows in groups for imp, i in rows]
    if not picks:
        print("No tiles with enough burned area to rank."); return
    fig, ax = plt.subplots(len(picks), 3, figsize=(13, 4.3 * len(picks)), squeeze=False)
    with torch.no_grad():
        for r, (g, X, Y, imp, i) in enumerate(picks):
            x = X[i:i+1].to(device)
            ax[r, 0].imshow(show(x)); ax[r, 0].contour(x[0, 6].cpu(), levels=[0.5], colors="yellow")
            ax[r, 0].set_title(f"SELECTED best case {r + 1}: {g} #{i}\nbefore + outline", fontsize=12)
            ax[r, 1].imshow(show(DEMO_MODEL(x))); ax[r, 1].set_title(f"SYNTHETIC: error inside outline\n{imp:.0%} lower than copying", fontsize=12)
            when = "Oct 21, 2020" if g.startswith("Pine Gulch") else "following summer"
            ax[r, 2].imshow(show(Y[i:i+1])); ax[r, 2].set_title(f"Real after ({when})", fontsize=12)
    _off(ax)
    fig.suptitle("SELECTED EXAMPLES, not typical: the tiles where Anvil beat copying by the most\n"
                 "(ranked by score and hand-picked; the averages are on the baseline slide)", fontsize=14)
    plt.tight_layout(rect=(0, 0, 1, 0.97)); plt.show()

gallery()
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}, "accelerator": "GPU",
                  "colab": {"provenance": [], "gpuType": "T4"}}
nbf.write(nb, "Anvil_Walkthrough.ipynb")
print(f"Wrote Anvil_Walkthrough.ipynb with {len(cells)} cells")
