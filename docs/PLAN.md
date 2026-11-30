# Anvil Terrain — project plan (draft v1)

_Status: draft. Owen has chosen the Anvil Terrain direction; details below are proposals
until confirmed in `decisions.md`._

## Goal

Train an image-to-image model that takes a pre-event satellite tile and a scenario
(wildfire first) and generates a plausible post-event tile. Optional control: burn
severity (low / moderate / high).

The outputs are **plausible visualizations, not forecasts**. The model knows nothing about
wind, fuel or terrain, and every generated image should be labeled as synthetic.

## Data

- **Where/when fires happened:** MTBS (Monitoring Trends in Burn Severity) perimeters and
  severity classes, US fires since 1984.
- **Imagery:** Sentinel-2 (10 m, 2015 onward) or Landsat (30 m, longer history), pulled
  through Google Earth Engine (free for students).
- **Shortcut option:** xBD before/after disaster dataset (higher resolution, includes
  wildfires; non-commercial license).
- **Pairs:** same-season pre-fire and post-fire scenes about a year apart, cloud-filtered,
  cut into 256×256 tiles. Target a few thousand pairs.
- **Held-out test fire:** a Colorado fire the model never trains on (candidates: Cameron
  Peak 2020, East Troublesome 2020).

## Model

1. **Baseline (must have):** pix2pix (conditional GAN) trained from scratch. Feasible on a
   free Colab GPU in hours.
2. **Stretch:** fine-tuned diffusion model conditioned on the "before" image
   (InstructPix2Pix- or ControlNet-style), with text prompts per scenario.
3. **Severity control:** feed the MTBS severity class as an extra input channel or label.

## Evaluation

- Side-by-side: real before → generated after → real after, on the held-out fire.
- Metrics: SSIM and FID on a held-out test split.
- Failure analysis: where does it just "paint everything brown"?

## Extras

- Track training energy and emissions with CodeCarbon (ties into Owen's AI energy StoryMap).
- Demo: a Gradio app or StoryMap where you pick a location and see it transformed.
- Ethics section: misuse of synthetic satellite imagery, labeling, limits of the model.

## Risks

- Season and cloud mismatch teaching the model the wrong change (snow, not fire).
- Shortcut learning ("make it brown").
- Data prep taking longer than training. This is the most likely schedule risk.

## Open questions (need Owen)

- Due date and milestone dates
- Does the class require training from scratch, or is fine-tuning allowed?
- Compute: free Colab, CU cluster, or paid GPUs?
- Individual or group project?
