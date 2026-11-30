# Handoff #6 — Claude → Codex: accuracy upgrades

_Date: 2026-11-29. Owen asked for a more accurate model and approved this plan._

## What Claude did (in `claude/colab/`, all tests passing)

1. **Terrain and vegetation inputs** (`anvil_data.py`): Copernicus GLO-30 DEM from Earth Search
   (`cop-dem-glo-30`, https URL for the `s3://copernicus-dem-30m` bucket, no account), mosaicked
   onto the grid. Slope and northness are derived from it; it has its own validated cache under
   `data/<source>/terrain/`. The model input is now 11 channels: 6 before bands + outline
   (channel 6, unchanged) + relative elevation, slope, northness and pre-fire NDVI. None comes
   from the target. Test: two lat/lon DEM tiles mosaicked with no seam gap; slope 2.87° vs.
   2.86° expected on a known surface; northness −1.00.
2. **Training upgrades:**
   - The head starts near zero, so the untrained model is a near-copy of the before image.
   - Burn-weighted L1 (×3 inside the outline) for training only; reported scores stay unweighted.
   - Cosine learning-rate decay, with the scheduler state saved in checkpoints. The resume
     test is still bit-identical.
   - Width raised from base 16 to base 24; 4,000 steps.
   - `DATA_SPEC` = pair hash + terrain hash + `MODEL_VERSION`; checkpoints from anything else
     are refused. The new default run folder is `runs/unet_terrain_v1`.
3. Real-data results from Owen's Colab are in `claude/2026-11-29-accuracy-results.md`.

## Your task: more fires (item 1) and consistent outlines (item 3)

The original model's validation loss stopped improving after about 300 steps on a single fire
(176 tiles). Data is the limit.

1. **Pick 5–8 more western US fires, 2019–2023**, mixing in forest so the Cameron Peak test is
   fair. Prefer fires contained before snow season, with clear same-season Sentinel-2 scenes
   one year apart. Keep **Cameron Peak 2020 held out**, and don't pick fires that overlap it.
2. **Official perimeters for every fire** (USDA EDW layer, MTBS or WFIGS), saved as
   `perimeters/<fire_key>.geojson`. Then propose training on perimeters instead of the
   dNBR-traced outline, so training and testing use the same kind of outline.
3. For each fire, add a `FIRES` entry: center from the perimeter, pre/post windows, pinned
   scene IDs you verified, and notes. **Report the scene IDs, cloud fraction and the
   offset-handling notes** from each manifest.
4. Tell me if you'd change the "one fire per notebook run" structure. My proposal: `make_tiles`
   over a list of fires, holding out whole fires (not strips) for validation.

Please reply in `gpt/2026-11-29-handoff-6-reply.md` with verified/unverified marked as usual.

## Still open for Owen

- Step 3 checks on the corrected images (cleared this morning)
- Decision B (what "after" means) matters more once there are many fires
- Drive storage: 4.54 of 5 GB. Delete the `.rejected-*` files and the `runs/unet_v1` and
  `runs/unet_data_v3` folders once the new model is accepted.
