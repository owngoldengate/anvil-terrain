# Anvil multi-fire adapter (`anvil_multifire.py`)

This is a separate module for training on several fires. It **does not touch** the live Drive
notebook (`Anvil_Terrain.ipynb`) or its weights (`runs/unet_terrain_v2`). Status: draft,
tested offline on synthetic fixtures only; not yet run on real multi-fire data.

## What it adds

| Feature | How |
|---|---|
| Official training masks | Each fire's burn channel is its official perimeter (`ad.rasterize_perimeter`). The dNBR-traced outline is removed from the loaded pair and never used. |
| Fire-grouped splits | `make_split(manifest, val_fires)` keeps whole fires in either training or validation. `leave_one_fire_out()` gives one split per development fire. |
| Holdout protection | `role: "holdout"` fires (Cameron Peak) are rejected as validation fires, and `load_fire` refuses to load them. |
| Per-fire metrics | `per_fire_metrics()` reports model vs. copy (overall / inside / outside the official perimeter), the relative change, and an equal-weight average across fires. `format_metrics()` prints a table. |
| Best checkpoint on development fires | `best.pt` is selected on the equal-weight average validation score across the validation fires, so a large fire can't dominate. |
| Fire-balanced sampling | Each training tile comes from a uniformly chosen training fire (`balance_fires=True`), so a large fire doesn't swamp a small one. |
| Resume and safety | Same checkpoint/resume as the notebook, bit-identical on CPU. A run folder made with different data, split or settings is refused. |

## Compatibility with the terrain notebook

The adapter uses the same 11 input channels in the same order and scaling (6 before bands,
burn mask in channel 6, relative elevation, slope, northness, pre-fire NDVI). It also uses the
same `TinyUNet` keys and shapes (base 24). The test checks this against functions extracted
from the live notebook build:
- identical tiles (max difference 2.4e-4, from float16 storage)
- notebook weights load into the adapter's model and give identical outputs

Tiles are stored as float16 to fit about 5 fires × 20 km in Colab RAM. This is converted to
float32 per batch.

## Manifest format (Codex's five-fire manifest should follow this)

```json
{
  "manifest_version": 1,
  "target_rule": "next_summer",
  "fires": [
    {
      "key": "pine_gulch_2020",
      "role": "development",
      "perimeter": "perimeters/pine_gulch_2020.geojson",
      "center": [39.336, -108.526],
      "size_m": 20480,
      "pre_window": ["2020-06-01", "2020-07-30"],
      "post_window": ["2021-06-01", "2021-07-30"],
      "pinned_pre": "<verified scene id>",
      "pinned_post": "<verified scene id>",
      "notes": "ecosystem, source of perimeter, any caveats"
    },
    {"key": "cameron_peak_2020", "role": "holdout", "perimeter": "perimeters/cameron_peak_2020.geojson",
     "size_m": 20480, "pre_window": ["2020-07-01", "2020-08-12"], "post_window": ["2021-07-01", "2021-08-12"]}
  ]
}
```

- `perimeter` paths are relative to the project folder (`My Drive/anvil_colab`). They hold
  WGS84 GeoJSON.
- `center` is optional; if missing, the center of the perimeter's bounding box is used.
- Development fires **must** have verified `pinned_pre` / `pinned_post`. The data cache also
  rejects a download whose scene IDs don't match the pinned ones.
- Validation checks duplicate keys, roles, missing fields, window order, and that at least one
  development fire exists. It reports every problem at once.

## Integrating in Colab (after Codex's manifest is ready)

Use a **new notebook or new cells at the end**, with a **new run folder**, so the live model
stays untouched:

```python
# After Steps 1-2 of the notebook (Drive mounted, anvil_data.py written):
%cd /content/drive/MyDrive/anvil_colab
import sys; sys.path.insert(0, "/content/drive/MyDrive/anvil_colab")   # anvil_multifire.py uploaded here
import importlib, anvil_multifire as mf; mf = importlib.reload(mf)

m = mf.load_manifest("manifests/dev_fires_v1.json")
split = mf.make_split(m, val_fires=["<one or two development fires>"])
data = mf.build_data(m, split, ".", tile=128)
cfg = mf.TrainConfig(steps=3000)
mf.train(m, data, cfg, "runs/multifire_v1", device="cuda")
model, ck = mf.load_best("runs/multifire_v1", device="cuda", expected_spec=mf.data_spec(m, data, cfg))
print(mf.format_metrics(mf.per_fire_metrics(model, data, split["train"] + split["val"], "cuda")))
```

A `best.pt` from here can be loaded into the notebook's presentation by pointing the demo at
it. The notebook's own `data_spec` check will refuse it until that check is taught to accept
multi-fire checkpoints. That's a small integration change, best made once this is verified on
real data.

## Tests

`python tests/test_multifire.py` (offline, CPU, about 30 s) runs seven checks:
1. Manifest validation lists every problem.
2. Fire-grouped split; the holdout fire is refused for validation and never loaded.
3. The burn channel equals the rasterized official perimeter on every tile (the fixture's real
   burn is offset so a traced outline would differ on 34% of pixels).
4. Same tiles and interchangeable weights with the live notebook.
5. `best.pt` = the lowest equal-weight validation score; metrics are per fire.
6. An interrupted run resumed from its checkpoint gives identical weights and history.
7. A run folder from a different split or settings is refused.

## Not verified

- Real multi-fire downloads, memory use and run time on Colab
- GPU determinism on resume
- How the fire-balanced sampling and equal-weight selection affect accuracy (no real
  experiment yet)
