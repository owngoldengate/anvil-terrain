# Anvil Terrain

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/owngoldengate/anvil-terrain/blob/main/Anvil_Terrain.ipynb)

**Anvil Terrain** is a small generative model, trained from scratch, that predicts what a landscape
will look like from space after a wildfire. You give it a Sentinel-2 satellite image from before
the fire, an outline of where the fire burns, and the shape of the land (elevation, slope, which
way slopes face). It produces a synthetic "after" image.

It is a class project for a generative AI course by Owen McMahon. Claude (Anthropic) and ChatGPT/Codex
(OpenAI) helped design and build it, and every step comes with a plain-language explanation.

## Try it

Click **Open in Colab** above. The notebook runs on the free tier of Google Colab with no paid
services and no accounts beyond Google. It:

1. downloads a public Sentinel-2 before/after pair for the 2020 Pine Gulch fire (Colorado), plus
   Copernicus 30 m elevation data, with no sign-up needed (Element 84 Earth Search),
2. walks through every step: copy-the-input baseline, overfitting one tile, training a small U-Net,
   comparing early and late outputs,
3. saves checkpoints to your own Google Drive so training can resume after a disconnect,
4. ends with a presentation section: slides, a live "draw your own fire" demo and a results gallery.

The 2020 Cameron Peak fire is held out as the final test the model never sees during training.

Colab will ask to connect to *your* Google Drive. That's where your downloads and checkpoints go.
Nothing is sent anywhere else.

## How the model works (short version)

- **Inputs (11 channels):** six Sentinel-2 bands (blue, green, red, near-infrared, two shortwave
  infrared), the burn outline, relative elevation, slope, northness, and pre-fire vegetation (NDVI).
- **Model:** a three-level U-Net (about 24 base channels) that predicts the *change* from the
  before image, so an untrained model starts out as "copy the input."
- **Training:** an L1 loss that weights burned pixels ×3, with a cosine learning-rate schedule.
  The best checkpoint is chosen on a held-out validation strip. Augmentation (180° turns and
  east-west flips) keeps the "northness" input physically correct.

## Results so far (Pine Gulch validation strip, mean absolute error, lower is better)

| Model | Overall | Inside burn | Outside burn |
|---|---|---|---|
| Copy the before image (baseline) | 0.0566 | 0.0767 | 0.0211 |
| Anvil Terrain v2 (best checkpoint, step 1050) | 0.0337 | 0.0429 | 0.0174 |
| Anvil Terrain v3 (best checkpoint, step 700) | **0.0340** | — | — |

Version 3 fixes a data-augmentation bug: rotating a tile used to scramble the "northness" terrain input.
It scores about the same as v2, which shows the fix didn't cost any accuracy and that the v3 number
comes from physically correct inputs. Both versions cut the copy baseline's error by about 40%.
See [docs/notes](docs/notes) for details.

## Repository layout

| Path | What it is |
|---|---|
| `Anvil_Terrain.ipynb` | The main notebook (the one the Colab link opens) |
| `colab/anvil_data.py` | Data helper: STAC search, scene loading, burn outlines, terrain, caching |
| `colab/build_notebook.py` | Generates the walkthrough notebook from source |
| `colab/tests/` | Offline tests that use synthetic data (no network needed) |
| `multifire/` | Adapter for training across several fires, with per-fire scores and leave-one-fire-out splits |
| `docs/` | Design, plan, decision log, plain-language explainers, results notes |
| `extras/earth_engine/` | Parked Google Earth Engine extraction draft |

## Run the tests locally

```bash
pip install numpy torch matplotlib pillow
python colab/tests/test_anvil_data.py
python colab/tests/test_notebook.py
python multifire/tests/test_multifire.py
```

## Data credits

- Sentinel-2 L2A imagery: Copernicus / ESA, via Element 84 Earth Search.
- Copernicus GLO-30 DEM: © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018,
  provided under COPERNICUS by the European Union and ESA.
- Fire perimeters: USDA Forest Service Enterprise Data Warehouse.

Satellite data, caches and model weights are not stored in this repo. The notebook downloads the
data itself.

## License

Code: MIT (see [LICENSE](LICENSE)).
