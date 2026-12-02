# Anvil Terrain

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/owngoldengate/anvil-terrain/blob/main/Anvil_Terrain.ipynb)

**Presentation website (walk-through slides, my process, live demo): https://owngoldengate.github.io/anvil-terrain/**  
Read-through version: https://owngoldengate.github.io/anvil-terrain/read.html

**Anvil Terrain** is a small generative model, trained from scratch, that generates what a landscape
could look like from space a few weeks after a wildfire, given where the fire was. You give it a Sentinel-2 satellite image from before
the fire, an outline of the fire area, and the shape of the land (elevation, slope, which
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
4. ends with a presentation section: slides, a live "draw your own fire" demo and a gallery of selected (best-case) examples.

The 2020 Cameron Peak fire is held out as the final test the model never sees during training
(result below: about a tie with copying the before image).

Colab will ask to connect to *your* Google Drive. That's where your downloads and checkpoints go.
Nothing is sent anywhere else.

## How the model works (short version)

- **Inputs (11 channels):** six Sentinel-2 bands (blue, green, red, near-infrared, two shortwave
  infrared), the burn outline, relative elevation, slope, northness, and pre-fire vegetation (NDVI).
- **Model:** a three-level U-Net (about 24 base channels) that predicts the *change* from the
  before image, so an untrained model starts out as "copy the input."
- **Training:** an L1 loss that weights pixels inside the burn outline ×3, with a cosine learning-rate schedule.
  The checkpoint is chosen on a held-out validation strip, so that strip's score is not an independent test. Augmentation (180° turns and
  east-west flips) keeps the "northness" input physically correct.

## Results so far

There are three separate results, and their numbers should not be compared with each other.

### 1. Pine Gulch checkpoint (the model in the notebook and demo)

Mean absolute error on the Pine Gulch **validation strip**, in the notebook's scaled reflectance
units (lower is better). These tiles were never trained on, but the same validation score was used
to **choose the checkpoint** (early stopping). That makes the numbers somewhat optimistic: they are
not an independent test. The independent test is the held-out 2020 Cameron Peak fire (section 2).

| Model | Overall | Inside outline | Outside outline |
|---|---|---|---|
| Copy the before image (baseline) | 0.0566 | 0.0767 | 0.0211 |
| Anvil Terrain v2 (checkpoint chosen at step 1050) | 0.0337 | 0.0429 | 0.0174 |
| Anvil Terrain v3 (checkpoint chosen at step 700) | **0.0340** | — | — |

- **Inside/outside the outline** means membership in a smoothed burn outline (about 100 m detail),
  not burned/unburned pixels. The outline includes unburned patches.
- **"After"** is the Sentinel-2 scene of 21 October 2020, about four weeks after containment
  (23 September 2020). It shows early post-fire condition, not the day of burning and not
  following-summer recovery.
- Version 3 fixes a data-augmentation bug: rotating a tile used to scramble the "northness" terrain
  input. It scores about the same as v2.

### 2. Final test: Cameron Peak (a fire the model never trained on)

The same v3 checkpoint (step 700), run on the 2020 Cameron Peak fire, conifer forest west of Fort
Collins (`site/Anvil_Final_Test.ipynb`, which runs the notebook's Step 10 unchanged). The model is
given the **official fire perimeter**, not an outline traced from the answer image. Same error
measure and units as section 1, over 208 tiles (lower is better).

| Model | Overall | Inside perimeter | Outside perimeter |
|---|---|---|---|
| Copy the before image (baseline) | 0.0472 | 0.0565 | 0.0320 |
| Anvil Terrain v3 (step 700) | **0.0469** | **0.0547** | 0.0341 |

- About a tie: 1% lower error overall, 3% lower inside the perimeter, 6% higher outside it.
  Anvil beats copying on only 34% of tiles (45% of tiles inside the perimeter).
- Harder than Pine Gulch: a different landscape (forest, not grass and sage), a coarser outline
  that includes unburned patches, and an "after" from the following summer (before 9 Aug 2020,
  after 4 Aug 2021, about 8 months after containment).
- Not perfectly blind: Cameron Peak was also scored a few times earlier in the project, including
  with earlier models.

### 3. Five-fire pilot (separate experiment, separate model)

An independent multi-fire experiment (run by the ChatGPT/Codex side of the project) on five
*other* development fires, using leave-one-fire-out folds. Pine Gulch is not one of the five, and
this is not the notebook's checkpoint: it is a multi-fire Terrain U-Net trained for a fixed
50 updates. Latest follow-up: five new 2.56 km sites, 13–38 km from the original sites, on the same
five fires and image dates. Scores are the equal-weight mean over fires (lower is better).

| Method | Six-band reflectance MAE | dNBR MAE |
|---|---|---|
| Copy the before image | 0.02906 | 0.21635 |
| **Regional median comparator** | **0.02592** | **0.16376** |
| Vegetation-stratified change estimator | 0.02599 | 0.16389 |
| Multi-fire Terrain U-Net (fixed 50 updates) | 0.02755 | 0.19320 |

On these new sites, a simple regional median beats the multi-fire U-Net on both measures, and the
vegetation-stratified estimator nearly ties it. The U-Net beats copying, but it doesn't yet beat a
simple regional comparator. The pilot predicts July 2021 from July 2019, so its "after" is the following
summer (recovery, weather and water levels included), not the Pine Gulch four-week scene.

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
| `docs/` | The website (GitHub Pages): slides, in-browser demo, best cases, results |
| `site/` | How the website is built: Colab export notebook, page source, assembly script |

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

Training data, caches and training checkpoints are not stored in this repo; the notebook downloads the
data itself. The website in `docs/` includes the trained model (as ONNX, 4 MB) and twelve small Pine
Gulch validation tiles so the demo can run in the browser.

## License

Code: MIT (see [LICENSE](LICENSE)).
