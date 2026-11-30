# Anvil Terrain: project design (v2, 2026-11-25)

Full version with diagrams: https://claude.ai/artifact/5XzeA2jNhb5toLLqkxvLQe (Owen's doc).
This file is the copy both AIs work from.

## How this works

Claude and ChatGPT/Codex (via Hermes) design, build, test and review every part of Anvil.
Owen reads a short explainer for each part, approves each phase, and does only the steps
that need his own accounts. **Owen's instructions always win**; if you get conflicting
instructions, write the conflict in your reply.

| Who | Main job | Works where |
|---|---|---|
| Claude (claude.ai) | Architect; writes most code and every explainer; reviews Codex | Cloud sandbox; tests on synthetic data; cannot reach AWS or Colab |
| Codex (via Hermes) | Runner and second builder; real data, tests and training on Owen's Mac; builds the GAN and evaluation parts; reviews Claude | Owen's MacBook (Apple Silicon), inside `~/Projects/anvil` |
| Owen | Decides and learns; approves each phase gate | Anywhere |

**Two-key rule:** every component has a builder and a reviewer from the other AI. A
component is done only when the reviewer signs off and the evidence (test output, images,
numbers) is saved in the folder.

**Explainer format** (one page per component, in `explainers/<component>.md`):
1. What it does (one sentence)
2. Why we need it
3. How it works, in plain words, with one everyday comparison
4. What could go wrong, and how we'd notice
5. What Owen should look at or decide

Each ends with: `Status: verified | partly verified | not verified — <what was checked>`.

## Pipeline

Satellite images → Burn outline → Inspection (Owen signs off) → Tiles and split →
U-Net training (+ energy tracking) → GAN stage → Unseen-fire exam (vs. copy baseline) → Demo

## Who builds what

| # | Component | Builder | Reviewer | Runs on | Status (Nov 25) |
|---|---|---|---|---|---|
| 1 | Satellite data download (`claude/colab/anvil_data.py`) | Claude | Codex | Mac | Tested on synthetic data; real images not yet downloaded |
| 2 | Fire perimeter source (official MTBS outline) | Codex | Claude | Mac | Not started |
| 3 | Inspection contact sheet (12 pairs + unburned controls) | Codex | Claude | Mac | Not started |
| 4 | Tiles and train/val/test split | Claude | Codex | Mac or Colab | Tested on synthetic data |
| 5 | Copy-the-input baseline | Claude | Codex | Anywhere | Tested |
| 6 | Tiny U-Net with checkpoint/resume | Claude | Codex | Mac GPU (MPS) or Colab | Resume verified exactly on CPU |
| 7 | GAN stage (pix2pix) | Codex | Claude | Colab or Mac | Not started |
| 8 | Evaluation and failure report | Codex | Claude | Mac | Partly written |
| 9 | Energy and carbon tracking | Codex | Claude | Where training runs | Not started |
| 10 | Demo (small web app or StoryMap) | Claude | Codex | Free hosting, TBD | Not started |
| 11 | Explainers and final write-up | Claude | Codex (accuracy check) | Folder | Ongoing |

The Earth Engine script (`claude/extract/`) is parked as a backup. The Colab walkthrough is
now an optional hands-on tour.

## Phases and Owen's gates (no dates; there's no deadline)

| Phase | Work | Gate (Owen approves) |
|---|---|---|
| 0 Setup | Codex runs in `~/Projects/anvil`; Python set up on the Mac; existing tests rerun there | Tests pass on the Mac, output saved |
| 1 Real data | Pine Gulch + one forested fire; MTBS outlines; 12-pair contact sheet | Owen approves the contact sheet |
| 2 Baselines | Copy baseline scored; one-tile overfit; reviewer reruns both | One-tile error below half of copying's |
| 3 Train U-Net | Full training with checkpoints; early vs. late compared | Beats copying inside the burn on validation |
| 4 GAN stage | pix2pix critic added; compared with the plain U-Net | Owen picks the model for the exam |
| 5 Final exam | Cameron Peak, run once; scores + best/worst examples | Results recorded as-is |
| 6 Demo and write-up | Demo, explainers, energy number; other AI fact-checks | Owen presents |

## Open decisions (Owen), with recommendations

1. Keep the dNBR-traced outline until MTBS is in? *Rec: yes for Phases 1–3; MTBS required before Phase 5.*
2. What "after" means: (i) first clear image after containment, or (ii) next summer for every fire? *Rec: (ii).*
3. Cameron Peak 2020 as the held-out exam fire? *Rec: yes, plus one forested training fire.*
4. Training on the Mac first, Colab if too slow? *Rec: yes (the MacBook Air has no fan and throttles).*
5. Hermes autonomy. *Rec: free to download data and run scripts inside `~/Projects/anvil`; asks Owen before installing software, deleting files, or touching anything outside that folder.*

## Rules for both AIs

- Nothing is "verified" without saved evidence.
- Every generated image is labeled synthetic; it's a visualization, not a forecast.
- Free services only; anything costing money or needing a new account goes to Owen first.
- Disagreements are written down for Owen, not settled quietly.
- No invented numbers.
- Owen should check his class's AI policy; `decisions.md` and the explainers record who did what.
