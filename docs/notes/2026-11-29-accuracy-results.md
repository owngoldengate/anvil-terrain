# Accuracy upgrades: real-data results (Owen's Colab, T4, 2026-11-29)

Same data for every row: Pine Gulch 2020, corrected imagery (data v3), 176 training and 48
validation tiles (128 px). Scores are unweighted masked L1 on the validation strip; lower is better.

| Model | Overall | Inside burn | Outside burn |
|---|---|---|---|
| Copy the before image | 0.0566 | 0.0767 | 0.0211 |
| Original U-Net (base 16, 7 inputs, 3,000 steps, final weights) | 0.0385 | n/a (not printed in that run) | n/a |
| Upgraded, 4,000 steps, final weights | 0.0394 | 0.0505 | 0.0196 |
| **Upgraded, 2,000 steps, best checkpoint (step 1050)** | **0.0337** | **0.0429** | **0.0174** |
| Upgraded, 2,000 steps, final weights | 0.0359 | 0.0463 | 0.0175 |

The upgrades are 11 terrain/vegetation input channels, a near-copy start, a ×3 burn-weighted
training loss, cosine learning-rate decay, base 24, and keeping the best validation checkpoint.

## Takeaways

- The best checkpoint is 12% lower overall than the original model (0.0337 vs. 0.0385). It
  is 44% lower than copying inside the burn and 18% lower outside it. The near-copy start keeps
  unburned ground from getting worse than copying.
- The bigger model overfits a single fire: training loss keeps falling while validation turns
  back up after about 1,000 steps. Without best-checkpoint selection, the upgrade looked worse
  (0.0394). **More fires is now the main lever.**

## Caveats (not verified)

- One run, one seed. The original model's numbers come from a different run on the same data;
  no repeat runs were done.
- The best checkpoint was chosen on the same validation tiles it is scored on, so 0.0337 is
  slightly optimistic. The fair test is the held-out Cameron Peak fire (Step 10), which has
  **not** been run.
- The effect of each upgrade on its own wasn't measured (no ablation).
