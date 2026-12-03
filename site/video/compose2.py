"""Scenes for the full Anvil demo (about 5.5 minutes). Reuses the first video's drawing helpers."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, "/tmp/vid")
import compose_v1 as C
from compose_v1 import W, H, FPS, SLATE, YELLOW, SHEET, INK2, MUTED, barlow, serif, canvas, text, wrap, up, panels, ir, tc, outlined, real, RAW

DOCS = Path("/home/claude/anvil-terrain/docs/assets")
DATA = json.loads((DOCS / "data.json").read_text())
META = {t["id"]: t for t in DATA["tiles"]}
PARTS = ["The idea", "The data", "The model", "Live demo", "A closer look", "Results"]

def footer(d, part):
    text(d, (120, H - 60), f"Anvil Terrain  |  Part {part} of 6: {PARTS[part - 1]}", barlow(28, "Medium"), MUTED)

def header(d, title, caption, width=1560):
    text(d, (120, 80), title, barlow(76, "Bold"), SHEET)
    y = 180
    for line in wrap(d, caption, serif(34), width):
        text(d, (120, y), line, serif(34), INK2); y += 48
    return y

def fade_col(c, a):
    return tuple(int(SLATE[j] + (v - SLATE[j]) * a) for j, v in enumerate(c))

# ---------- a notebook figure on a white card ----------
CROP = {1: 150, 2: 120, 3: 98, 4: 52, 5: 140, 6: 140, 7: 100}
def figure(k):
    im = Image.open(DOCS / "slides" / f"slide_{k}.png").convert("RGB")
    return im.crop((0, CROP[k], im.width, im.height))

def card(im, fig, top, box_w=1680, box_h=None):
    box_h = box_h or (H - 110 - top)
    pad = 28; s = min((box_w - 2 * pad) / fig.width, (box_h - 2 * pad) / fig.height)
    f = fig.resize((round(fig.width * s), round(fig.height * s)), Image.LANCZOS)
    cw, ch = f.width + 2 * pad, f.height + 2 * pad
    x, y = (W - cw) // 2, top
    d = ImageDraw.Draw(im); d.rounded_rectangle([x, y, x + cw, y + ch], radius=12, fill=(255, 255, 255))
    im.paste(f, (x + pad, y + pad)); return (x + pad, y + pad, f.width, f.height)

def fig_scene(part, title, caption, k):
    def make():
        im = canvas(); d = ImageDraw.Draw(im); y = header(d, title, caption)
        card(im, figure(k), y + 24); footer(d, part); return im
    return make

def s_training():
    im0 = canvas(); d = ImageDraw.Draw(im0)
    y = header(d, "Training", "2,000 steps of 16 tiles each, about two minutes on a free Colab GPU. Error on held-back tiles was lowest at step 700, so that version is kept; after that it starts to overfit.")
    full = im0.copy(); fx, fy, fw, fh = card(full, figure(6), y + 24)
    blank = im0.copy(); card(blank, Image.new("RGB", figure(6).size, (255, 255, 255)), y + 24)
    footer(ImageDraw.Draw(full), 3); footer(ImageDraw.Draw(blank), 3)
    n = 14 * FPS; x0 = fx + int(fw * 0.10)        # leave the axis labels visible from the start
    def frame(i):
        u = np.clip((i / FPS - 0.6) / 4.0, 0, 1); u = 0.5 - 0.5 * np.cos(np.pi * u)
        xr = int(x0 + (fx + fw - x0) * u)
        out = blank.copy(); out.paste(full.crop((0, 0, xr, H)), (0, 0)); return out
    return frame, n

# ---------- text rows that appear one by one ----------
def rows_scene(part, title, caption, rows, seconds, label_w=380, first=0.8, step=1.4, size=36):
    n = int(seconds * FPS)
    def frame(i):
        t = i / FPS; im = canvas(); d = ImageDraw.Draw(im)
        y = header(d, title, caption) + 60
        for k, (lab, s) in enumerate(rows):
            a = float(np.clip((t - first - step * k) / 0.5, 0, 1))
            yy = y
            if a > 0:
                text(d, (120, y), lab, barlow(size + 8, "Bold"), fade_col(YELLOW, a))
                for line in wrap(d, s, serif(size), 1680 - label_w - 120):
                    text(d, (120 + label_w, yy + 4), line, serif(size), fade_col(SHEET, a)); yy += int(size * 1.42)
            else:
                yy += int(size * 1.42) * len(wrap(d, s, serif(size), 1680 - label_w - 120))
            y = max(yy, y + 60) + 34
        footer(d, part); return im
    return frame, n

def s_title():
    im = canvas(); d = ImageDraw.Draw(im)
    text(d, (160, 330), "Anvil Terrain", barlow(170, "Bold"), (255, 255, 255))
    f = barlow(54, "Medium"); x = 166; y = 560
    for word in "After-fire Neural Visualizer from Imagery and Landforms".split():
        if word not in ("from", "and"):
            text(d, (x, y), word[0], barlow(54, "Bold"), YELLOW); x += d.textlength(word[0], font=barlow(54, "Bold"))
            text(d, (x, y), word[1:], f, INK2); x += d.textlength(word[1:] + " ", font=f)
        else:
            text(d, (x, y), word, f, INK2); x += d.textlength(word + " ", font=f)
    text(d, (166, 670), "A full demo: the idea, the data, the model, the live website and the results", serif(40), SHEET)
    text(d, (166, 740), "Owen McMahon, fall 2026", barlow(36, "SemiBold"), YELLOW)
    return im

def s_why():
    return rows_scene(1, "Why generate an after-fire image?",
        "Anvil answers a what-if question: if a fire burned here, what might this ground look like from space a few weeks later?",
        [("Picture a scenario", "Show a possible fire on a real, local landscape instead of a generic photo, for planning talks or teaching."),
         ("Practice data", "Synthetic before-and-after pairs could help test tools that map burns from satellite images."),
         ("Learn the limits", "A small, open test of what a generative model can learn about burns from free data, and where it fails.")],
        15, first=1.2, step=2.0)

def s_inputs():
    frame, n = C.s_inputs()
    extra = 5 * FPS
    def f2(i):
        im = frame(min(i, n - 1)); d = ImageDraw.Draw(im)
        d.rectangle([0, H - 100, W, H], fill=SLATE); footer(d, 2); return im
    return f2, n + extra

# ---------- closer look ----------
def scene4(title, caption, tile, kind, before_lab, before_sub, real_sub):
    x = np.load(RAW / f"t{tile}_{kind}_in.npy"); o = np.load(RAW / f"t{tile}_{kind}_out.npy")
    im = canvas(); d = ImageDraw.Draw(im); header(d, title, caption)
    b = outlined(ir(x), x[6]) if kind == "traced" else up(ir(x))
    panels(im, [(b, before_lab, before_sub), (ir(o), "Anvil's after image", "infrared view, synthetic"),
                (tc(o), "Anvil's after image", "true color, synthetic"), (real(tile), "The real after image", real_sub)])
    text(d, (120, 940), "Infrared view: plants show green, burn scars red-brown. The yellow line is the outline.", serif(28), MUTED)
    footer(d, 5); return im

def s_traced():
    return scene4("The real outline, up close", "Shown in infrared, where burns stand out: Anvil turns the land inside the outline red-brown and leaves the rest alone.",
                  0, "traced", "Before + outline", f"infrared view, {round(100 * META[0]['inside_share'])}% inside", "true color, Oct 21, 2020")

def s_none():
    return scene4("No fire, up close", "Same tile with the outline removed: the output stays close to the before image. The model follows the outline it is given.",
                  0, "none", "Before, no outline", "infrared view", "the real fire happened anyway")

def s_draw():
    seq = json.loads((RAW / "draw.json").read_text()); outs = np.load(RAW / "draw_out.npy").astype(np.float32)
    masks = np.load(RAW / "draw_mask.npy"); x = np.load(RAW / "draw_in.npy"); n = len(seq) + 60
    base_ir = ir(x)
    def frame(i):
        k = min(i, len(seq) - 1)
        im = canvas(); d = ImageDraw.Draw(im)
        header(d, "A growing fire, up close", "A made-up fire on tile #8, growing frame by frame. The scar only appears once the fire covers most of the tile, because Anvil learned from large burns.")
        panels(im, [(outlined(base_ir, masks[k]), "Before + your fire", f"covers {round(100 * masks[k].mean())}% of the tile"),
                    (ir(outs[k]), "Anvil's after image", "infrared view, synthetic"), (tc(outs[k]), "Anvil's after image", "true color, synthetic")])
        text(d, (120, 940), "Infrared view: plants show green, burn scars red-brown.", serif(28), MUTED)
        footer(d, 5); return im
    return frame, n

def s_tiles():
    ids = [4, 13, 24, 38, 8]; per = 3.6 * FPS; xf = 9
    imgs = [scene4("More tiles it never trained on", "Each with its real outline. These were spread by how much of the tile is inside the outline, not picked by score.",
                   i, "traced", f"Tile #{i} + outline", f"infrared view, {round(100 * META[i]['inside_share'])}% inside", "true color, Oct 21, 2020") for i in ids]
    n = int(per * len(ids))
    def frame(i):
        k = int(i // per); j = i - k * per
        if k < len(ids) - 1 and j >= per - xf: return Image.blend(imgs[k], imgs[k + 1], (j - (per - xf)) / xf)
        return imgs[min(k, len(ids) - 1)]
    return frame, n

def s_bands():
    names = ["Blue", "Green", "Red", "Near-infrared", "Shortwave IR 1", "Shortwave IR 2"]
    ins, outs = [], []
    for t in (0, 4, 8, 13, 24, 38):
        x = np.load(RAW / f"t{t}_traced_in.npy"); o = np.load(RAW / f"t{t}_traced_out.npy"); m = x[6] > 0.5; dd = o - x[:6]
        ins.append(dd[:, m]); outs.append(dd[:, ~m])
    I = np.concatenate(ins, 1).mean(1); O = np.concatenate(outs, 1).mean(1)
    n = 14 * FPS; zero, scale, top = 660, 1900, 330          # zero line y, px per unit of change
    def frame(i):
        t = i / FPS; im = canvas(); d = ImageDraw.Draw(im)
        header(d, "It learned the infrared signal of a burn",
               "Averaged over six demo tiles. Inside the outline Anvil lowers near-infrared and raises shortwave infrared: the change the burn index (dNBR) measures in real burns.")
        g = float(np.clip((t - 0.8) / 2.0, 0, 1)); g = 0.5 - 0.5 * np.cos(np.pi * g)
        d.line([(160, zero), (1760, zero)], fill=MUTED, width=2)
        text(d, (150, zero), "no change", serif(24), MUTED, "rm")
        for k, nm in enumerate(names):
            cx = 330 + k * 250
            for j, (v, col) in enumerate(((I[k], YELLOW), (O[k], (120, 150, 165)))):
                x0 = cx - 70 + j * 74; h = v * scale * g
                d.rectangle([x0, min(zero, zero - h), x0 + 62, max(zero, zero - h)], fill=col)
            text(d, (cx, 935), nm, barlow(32, "SemiBold"), SHEET, "mm")
        text(d, (1100, top + 40), "Inside the outline", barlow(32, "SemiBold"), SHEET); d.rectangle([1060, top + 46, 1088, top + 70], fill=YELLOW)
        text(d, (1100, top + 84), "Outside the outline", barlow(32, "SemiBold"), SHEET); d.rectangle([1060, top + 90, 1088, top + 114], fill=(120, 150, 165))
        footer(d, 5); return im
    return frame, n

# ---------- results ----------
def s_score():
    return fig_scene(6, "Beating the simple bar on Pine Gulch",
        "On 48 held-back tiles, Anvil's error is 0.0340 against 0.0566 for copying the before image: 40% lower. These tiles also chose the checkpoint, so it is a little optimistic.", 5)()

def s_cameron():
    cp = DATA["cameron"]; im = canvas(); d = ImageDraw.Draw(im)
    header(d, "The final test: Cameron Peak", "A conifer forest fire west of Fort Collins that the model never trained on, given the official fire perimeter. Its after image is the next summer.")
    ex = cp["example"]; load = lambda p: Image.open(DOCS.parent / p).convert("RGB")
    size, gap, x0, top = 330, 36, 120, 360
    for k, (p, lab, sub) in enumerate([(ex["before"], "Before + perimeter", "true color"), (ex["anvil"], "Anvil's after image", "synthetic"), (ex["real"], "The real after image", "Aug 4, 2021")]):
        x = x0 + k * (size + gap); im.paste(up(load(p), size), (x, top))
        text(d, (x, top + size + 18), lab, barlow(32, "SemiBold"), SHEET); text(d, (x, top + size + 58), sub, serif(24), MUTED)
    rx = 1300
    text(d, (rx, top), "Error on 208 tiles", barlow(40, "Bold"), SHEET)
    for k, (lab, v) in enumerate([("Copy the before image", cp["copy"]["all"]), ("Anvil", cp["model"]["all"])]):
        y = top + 80 + k * 70
        text(d, (rx, y), lab, serif(32), INK2); text(d, (1800, y), f"{v:.4f}", barlow(40, "Bold"), YELLOW if lab == "Anvil" else SHEET, "ra")
    y = top + 250
    for line in wrap(d, f"About a tie. Anvil beats copying on only {round(100 * cp['share_beats_all'])}% of tiles. The land, the outline and the timing all changed at once.", serif(30), 500):
        text(d, (rx, y), line, serif(30), SHEET); y += 44
    text(d, (120, 940), "This fire was also scored earlier in the project, so it is not a perfectly blind test. Typical tile shown, not a best case.", serif(28), MUTED)
    footer(d, 6); return im

def s_fifteen():
    im = canvas(); d = ImageDraw.Draw(im)
    header(d, "Does more training data help?", "A follow-up model trained on 12 other fires (four sites each) and tested on three it never saw. Error, lower is better.")
    cols = [("Held-out fire", 120, "la"), ("Copy", 1000, "ra"), ("Typical change rule", 1420, "ra"), ("U-Net", 1760, "ra")]
    y = 360
    for lab, x, an in cols: text(d, (x, y), lab, barlow(38, "Bold"), YELLOW, an)
    d.line([(120, y + 60), (1760, y + 60)], fill=MUTED, width=2)
    rows = [("Woodhead", "0.03560", "0.02623", "0.02536"), ("Dolan", "0.08653", "0.07298", "0.07267"),
            ("Holiday Farm", "0.04525", "0.04297", "0.04754"), ("Average", "0.05579", "0.04739", "0.04852")]
    for k, r in enumerate(rows):
        yy = y + 90 + k * 72
        for (lab, x, an), v in zip(cols, r):
            f = barlow(38, "Bold") if k == 3 else serif(34)
            text(d, (x, yy), v, f, SHEET, an)
    text(d, (120, 830), "The U-Net edged ahead on Woodhead and Dolan, but did worse than copying on Holiday Farm,", serif(32), INK2)
    text(d, (120, 878), "so a simple rule (add the typical change) still wins on average. That is the bar for the next version.", serif(32), INK2)
    footer(d, 6); return im

def s_limits():
    return rows_scene(6, "What it can't do", "Honest limits, so nobody mistakes a picture for a prediction.",
        [("One fire", "Trained on Pine Gulch only: grass, sage and pinyon-juniper. On a forest fire it about ties with copying."),
         ("Small fires", "A made-up fire barely registers unless it covers most of the tile."),
         ("No weather or fuel", "It sees terrain, but not wind, fuel, weather or how hot the fire burned."),
         ("Smooth images", "Its pictures are blurrier than real satellite images."),
         ("Not a forecast", "Every image is synthetic: a scenario someone chose, not where a fire will go.")],
        16, label_w=420, first=0.8, step=1.6, size=34)

def s_future():
    return rows_scene(6, "What comes next", "The next version should beat the simple rule, not just copying.",
        [("Many fires", "Train on many fires; a 15-fire notebook is already built and tested."),
         ("More inputs", "Add weather and fuel data, and time since the fire."),
         ("Burn severity", "Predict how badly each spot burned and compare with official burn maps."),
         ("Any fire shape", "Train with random outline shapes so small fires work."),
         ("Sharper images", "Try a diffusion model for sharper pictures and several possible outcomes.")],
        15, label_w=420, first=0.8, step=1.5, size=34)

def s_end():
    im = canvas(); d = ImageDraw.Draw(im)
    text(d, (160, 330), "Try it yourself", barlow(120, "Bold"), (255, 255, 255))
    text(d, (166, 500), "owngoldengate.github.io/anvil-terrain", barlow(64, "SemiBold"), YELLOW)
    text(d, (166, 610), "Code, notebook and notes: github.com/owngoldengate/anvil-terrain", serif(36), SHEET)
    text(d, (166, 670), "Owen McMahon, fall 2026. Code written and checked with Claude and ChatGPT/Codex.", serif(32), INK2)
    text(d, (166, 860), "Imagery: Copernicus Sentinel-2 via Element 84 Earth Search. Elevation: Copernicus GLO-30 DEM.", serif(26), MUTED)
    return im

SCENES = [
    ("01_title", s_title, 6.0),
    ("02_why", s_why, None),
    ("03_fire", fig_scene(1, "The fire: Pine Gulch, 2020", "Free Sentinel-2 satellite images of the same 5 km area near Grand Junction, Colorado: October 2019, and October 21, 2020, about four weeks after the fire was put out.", 1), 12.0),
    ("04_infrared", fig_scene(2, "Infrared makes the burn obvious", "Healthy plants reflect near-infrared light; burned ground reflects shortwave infrared. The burn index (dNBR) compares the two dates and is used to draw the outline.", 2), 13.0),
    ("05_task", fig_scene(2, "The task", "Given the before image, an outline of where the fire was, and the terrain, generate the after image. The target is the real image about four weeks after the fire.", 3), 13.0),
    ("06_inputs", s_inputs, None),
    ("07_unet", fig_scene(3, "The model: a small U-Net", "It shrinks each 128-pixel tile to see wide patterns, then rebuilds it, with shortcuts that keep fine detail. It predicts the change and adds it to the before image.", 4), 13.0),
    ("08_training", s_training, None),
    ("09_learns", fig_scene(3, "What it learns", "One held-back tile: the before image, the model early in training (step 200), after training, and the real after image.", 7), 12.0),
    ("10_site", None, None),          # the website recording, encoded separately
    ("11_traced", s_traced, 10.0),
    ("12_none", s_none, 9.0),
    ("13_draw", s_draw, None),
    ("14_tiles", s_tiles, None),
    ("15_bands", s_bands, None),
    ("16_score", s_score, 12.0),
    ("17_cameron", s_cameron, 16.0),
    ("18_fifteen", s_fifteen, 14.0),
    ("19_limits", s_limits, None),
    ("20_future", s_future, None),
    ("21_end", s_end, 9.0),
]
