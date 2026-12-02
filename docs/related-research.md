# How Anvil compares with published research

Anvil does conditional synthesis: it is told where a fire burned and draws what the satellite image
looks like afterward. Published wildfire deep learning mostly runs the other way, or predicts a
single number instead of an image. The few papers that do generate post-fire imagery are either
much larger than Anvil or skip the baselines Anvil uses.

## Where Anvil fits

### Mapping burns from imagery

The most common use of U-Nets on wildfire imagery is segmentation: finding burned pixels in an
image taken after the fire. [Knopp 2020](https://doi.org/10.3390/rs12152422) trained a U-Net on
184 post-fire Sentinel-2 scenes, mostly Mediterranean, and reached 0.98 overall accuracy (kappa
0.94) on held-out tiles. They found that adding near-infrared and shortwave-infrared bands to the
visible ones clearly helped. Anvil uses the same six bands and the same family of network, but
runs the problem backward: the burn outline is an input, and the after image is the output.

### Predicting spread and severity

[Huot 2022](https://doi.org/10.1109/TGRS.2022.3192974) built a US-wide dataset for predicting
tomorrow's fire area at 1 km. Their network beat a persistence baseline, but the previous day's
fire mask carried almost all of the skill. Anvil does not predict where a fire goes. It is given
the outline.

The closest goal to Anvil's is predicting burn severity (dNBR) before or without post-fire
imagery. [Wells 2023](https://doi.org/10.1071/WF22200) did this with random forests for two 2020
Colorado fires, East Troublesome and Grizzly Creek, using fuels, pre-fire weather, terrain and
Sentinel-2 inputs. Within a fire, the models explained about half to two-thirds of the variation
(validation R² 0.64 and 0.48). Trained on one fire and tested on the other, agreement with mapped
severity fell to about chance (kappa −0.01 and 0.11). The important predictors also differed
between the two fires. This matches Anvil's own final test: a model trained on Pine Gulch nearly
tied with copying the before image on Cameron Peak.

### Generating satellite images

[Hu 2023](https://doi.org/10.1016/j.rse.2023.113522) is the strongest generative comparison. They
trained a ResNet-based pix2pix to turn Sentinel-1 radar into Sentinel-2 infrared composites over
304 Canadian fires, splitting by fire: 281 for training and 23 for testing. Burn indices from the
generated images tracked the real ones (r = 0.84 for dNBR when a real pre-fire image was used).
Severity maps built entirely from generated images were much weaker than maps from real imagery:
kappa 0.39 versus 0.77. That model is translating between sensors, not imagining a fire, and it
works at roughly 280 times Anvil's number of training fires.

The task closest to Anvil's is a 2026 preprint,
[Martin 2026](https://doi.org/10.48550/arXiv.2604.02479), which asks a pretrained Earth-observation
diffusion model to paint post-wildfire Sentinel-2 images from burn masks, without retraining. It is
color-only, with no infrared and so no NBR. It was scored on 10 test tiles with image-quality
proxies, and it reports no copy-the-before-image baseline. It has not been peer-reviewed.

## Baselines and design

Comparing against "nothing changed" is standard in Earth-surface forecasting, where it is called
persistence. [Benson 2024](https://doi.org/10.1109/CVPR52733.2024.02625) found that models trained
on the earlier EarthNet2021 benchmark did not consistently beat even a seasonal-average baseline.
Their own vegetation forecaster predicts the last cloud-free observation plus a learned change,
which is the same "before plus change" design Anvil uses. Their advantage over simple baselines
also shrank on unseen locations.

Two things stay open for Anvil. The first is whether more fires close the gap the way the
larger studies suggest. The second is whether a model given weather and fuels, as Wells used,
generalizes better than one given terrain alone.

Coverage: the papers I read came to me as an automatic summary of their full text, not the text
itself, so check an exact number against the paper before reusing it. For Hu 2023, the conclusion
section was cut off. No literature database connector was available, so the search used the web
and Crossref only.
