"""Frames for the Anvil demo video (1920x1080, 30 fps). Model outputs come from the in-browser
demo (capture.py); terrain inputs come from the demo's own tile file."""
import json, math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("agg")
from matplotlib import cm

W, H, FPS = 1920, 1080, 30
CAP = Path("/tmp/vid/cap"); SITE = Path("/tmp/sitefilm"); FONTS = Path("/tmp/sitefilm/fonts")
SLATE, YELLOW, SHEET, INK2, MUTED = (34, 49, 58), (233, 197, 63), (238, 240, 238), (223, 229, 226), (163, 176, 182)

def barlow(size, w="SemiBold"):
    return ImageFont.truetype(str(FONTS / f"BarlowCondensed-{w}.ttf"), size)
def serif(size, weight=400, italic=False):
    f = ImageFont.truetype(str(FONTS / ("SourceSerif4-Italic.ttf" if italic else "SourceSerif4.ttf")), size)
    try: f.set_variation_by_axes([weight, min(max(size, 8), 60)])
    except Exception: pass
    return f

def canvas():
    return Image.new("RGB", (W, H), SLATE)

def text(d, xy, s, font, fill=SHEET, anchor="la"):
    d.text(xy, s, font=font, fill=fill, anchor=anchor)

def wrap(d, s, font, width):
    words, lines, cur = s.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if d.textlength(t, font=font) <= width: cur = t
        else: lines.append(cur); cur = w
    lines.append(cur); return lines

def header(d, title, caption):
    text(d, (120, 90), title, barlow(76, "Bold"), SHEET)
    y = 190
    for line in wrap(d, caption, serif(36), 1500):
        text(d, (120, y), line, serif(36), INK2); y += 52

def up(img, size=384):
    return img.convert("RGB").resize((size, size), Image.NEAREST)

def panels(im, items, top=390, size=384, gap=48):
    """items: [(PIL image, label, sublabel)]"""
    d = ImageDraw.Draw(im)
    x0 = (W - (len(items) * size + (len(items) - 1) * gap)) // 2
    for k, (p, lab, sub) in enumerate(items):
        x = x0 + k * (size + gap)
        im.paste(up(p, size), (x, top))
        text(d, (x, top + size + 22), lab, barlow(36, "SemiBold"), SHEET)
        if sub: text(d, (x, top + size + 66), sub, serif(26), MUTED)

def footer(d, s="Anvil Terrain  |  live demo"):
    text(d, (120, H - 60), s, barlow(28, "Medium"), MUTED)

RAW = Path("/tmp/vid/raw")
def ir(a):   # SWIR2 / NIR / green, like the notebook's swir_false_color (gain 2.5 on reflectance = 1.5 on model units)
    return Image.fromarray((np.clip(np.stack([a[5], a[3], a[1]], -1) * 1.5, 0, 1) * 255).astype(np.uint8))
def tc(a):
    return Image.fromarray((np.clip(np.stack([a[2], a[1], a[0]], -1) * 2.1, 0, 1) * 255).astype(np.uint8))
def outlined(img, mask, size=384):
    """Upscale, then draw the outline's edge in yellow (no fill, so the colors stay readable)."""
    im = up(img, size); m = np.asarray(Image.fromarray((mask > 0.5).astype(np.uint8) * 255).resize((size, size), Image.NEAREST)) > 127
    e = m & ~(np.roll(m, 3, 0) & np.roll(m, -3, 0) & np.roll(m, 3, 1) & np.roll(m, -3, 1))
    e[:2, :] = e[-2:, :] = e[:, :2] = e[:, -2:] = False
    a = np.asarray(im).copy(); a[e] = YELLOW; return Image.fromarray(a)
def real(tile):
    return Image.open(SITE / "assets" / "tiles" / f"t{tile}_real.png")

def scene4(title, caption, tile, kind, before_lab, before_sub, real_sub, legend=True):
    x = np.load(RAW / f"t{tile}_{kind}_in.npy"); o = np.load(RAW / f"t{tile}_{kind}_out.npy")
    im = canvas(); d = ImageDraw.Draw(im); header(d, title, caption)
    b = outlined(ir(x), x[6]) if kind == "traced" else up(ir(x))
    panels(im, [(b, before_lab, before_sub), (ir(o), "Anvil's after image", "infrared view, synthetic"),
                (tc(o), "Anvil's after image", "true color, synthetic"), (real(tile), "The real after image", real_sub)])
    if legend: text(d, (120, 940), "Infrared view: plants show green, burn scars red-brown.", serif(28), MUTED)
    footer(d); return im

# ---------- scene builders: each returns a function frame(i) -> PIL image, and a frame count ----------
def s_title():
    im = canvas(); d = ImageDraw.Draw(im)
    text(d, (160, 330), "Anvil Terrain", barlow(170, "Bold"), (255, 255, 255))
    f = barlow(54, "Medium"); x = 166; y = 560
    for word in "After-fire Neural Visualizer from Imagery and Landforms".split():
        if word[0] in "ANVIL" and word not in ("from", "and"):
            text(d, (x, y), word[0], barlow(54, "Bold"), YELLOW); x += d.textlength(word[0], font=barlow(54, "Bold"))
            text(d, (x, y), word[1:], f, INK2); x += d.textlength(word[1:] + " ", font=f)
        else:
            text(d, (x, y), word, f, INK2); x += d.textlength(word + " ", font=f)
    text(d, (166, 670), "A demo of the trained model running live in a web browser", serif(40), SHEET)
    text(d, (166, 740), "Owen McMahon, fall 2026", barlow(36, "SemiBold"), YELLOW)
    return im

def tile_channels(tile):
    a = np.frombuffer((SITE / "assets" / "tiles" / f"t{tile}.f16").read_bytes(), np.float16).astype(np.float32).reshape(11, 128, 128)
    return a

def colorize(a, cmap, lo=None, hi=None):
    lo = np.nanpercentile(a, 2) if lo is None else lo; hi = np.nanpercentile(a, 98) if hi is None else hi
    t = np.clip((a - lo) / (hi - lo + 1e-8), 0, 1)
    return Image.fromarray((matplotlib.colormaps[cmap](t)[..., :3] * 255).astype(np.uint8))

def s_inputs():
    a = tile_channels(0)
    rgb = Image.fromarray((np.clip(np.stack([a[2], a[1], a[0]], -1) * 2.1, 0, 1) * 255).astype(np.uint8))
    mask = Image.fromarray(np.where(a[6] > 0.5, 255, 40).astype(np.uint8)).convert("RGB")
    mask = Image.fromarray(np.where(a[6][..., None] > 0.5, np.array(YELLOW), np.array((52, 66, 74))).astype(np.uint8))
    ins = [(rgb, "Before image", "6 color + infrared bands"), (mask, "Burn outline", "where the fire was"),
           (colorize(a[7], "gist_earth"), "Elevation", "from a terrain map"), (colorize(a[8], "Greys_r"), "Slope", "steepness"),
           (colorize(a[9], "RdBu_r", -1, 1), "Slope direction", "north-facing = blue"), (colorize(a[10], "YlGn"), "Greenness", "vegetation before")]
    out = ir(np.load(RAW / "t0_traced_out.npy"))
    n = 8 * FPS
    def frame(i):
        t = i / FPS
        im = canvas(); d = ImageDraw.Draw(im)
        text(d, (120, 90), "What the model sees", barlow(76, "Bold"), SHEET)
        text(d, (120, 190), "11 numbers for every 10 m pixel, in tiles 1.28 km across", serif(36), INK2)
        size, gx, gy = 220, 300, 330
        for k, (p, lab, sub) in enumerate(ins):
            alpha = np.clip((t - 0.3 - 0.25 * k) / 0.4, 0, 1)
            if alpha <= 0: continue
            x, y = 120 + (k % 3) * gx, 300 + (k // 3) * gy
            tile = Image.blend(Image.new("RGB", (size, size), SLATE), up(p, size), float(alpha))
            im.paste(tile, (x, y))
            c = tuple(int(SLATE[j] + (v - SLATE[j]) * alpha) for j, v in enumerate(SHEET))
            cm_ = tuple(int(SLATE[j] + (v - SLATE[j]) * alpha) for j, v in enumerate(MUTED))
            text(d, (x, y + size + 14), lab, barlow(32, "SemiBold"), c)
            text(d, (x, y + size + 54), sub, serif(23), cm_)
        a2 = np.clip((t - 2.2) / 0.5, 0, 1)
        if a2 > 0:
            bx, by, bw, bh = 1010, 470, 300, 190
            col = tuple(int(SLATE[j] + (v - SLATE[j]) * a2) for j, v in enumerate(YELLOW))
            d.line([(950, 565), (bx - 12, 565)], fill=col, width=6); d.polygon([(bx - 12, 551), (bx + 4, 565), (bx - 12, 579)], fill=col)
            d.rounded_rectangle([bx, by, bx + bw, by + bh], radius=14, outline=col, width=4)
            ct = tuple(int(SLATE[j] + (v - SLATE[j]) * a2) for j, v in enumerate(SHEET))
            text(d, (bx + bw / 2, by + 58), "Small U-Net", barlow(44, "Bold"), ct, "mm")
            text(d, (bx + bw / 2, by + 112), "1.1 million weights,", serif(24), ct, "mm")
            text(d, (bx + bw / 2, by + 144), "trained from scratch", serif(24), ct, "mm")
        a3 = np.clip((t - 3.2) / 0.5, 0, 1)
        if a3 > 0:
            col = tuple(int(SLATE[j] + (v - SLATE[j]) * a3) for j, v in enumerate(YELLOW))
            d.line([(bx + bw + 12, 565), (1400, 565)], fill=col, width=6); d.polygon([(1400, 551), (1416, 565), (1400, 579)], fill=col)
            tile = Image.blend(Image.new("RGB", (384, 384), SLATE), up(out), float(a3)); im.paste(tile, (1436, 373))
            ct = tuple(int(SLATE[j] + (v - SLATE[j]) * a3) for j, v in enumerate(SHEET))
            text(d, (1436, 777), "Anvil's after image", barlow(36, "SemiBold"), ct)
            text(d, (1436, 821), "infrared view: burn scar in red-brown", serif(26), tuple(int(SLATE[j] + (v - SLATE[j]) * a3) for j, v in enumerate(MUTED)))
        footer(d); return im
    return frame, n

def s_site():
    im = canvas(); d = ImageDraw.Draw(im)
    shot = Image.open(CAP / "site_demo.jpg").convert("RGB")
    w = 1500; h = round(shot.height * w / shot.width); shot = shot.resize((w, h), Image.LANCZOS)
    im.paste(shot, ((W - w) // 2, 40))
    text(d, (W // 2, 40 + h + 52), "It runs in the browser: open the website, pick a tile, choose where the fire was.", serif(36), SHEET, "mm")
    return im

def s_traced():
    return scene4("1. The real burn outline", "Given where the fire burned, Anvil draws a burn scar inside the outline and leaves the rest alone.",
                  0, "traced", "Before + outline", "infrared view, 84% inside", "true color, Oct 21, 2020")

def s_none():
    return scene4("2. No fire", "Same tile with the outline removed: the output stays close to the before image. The model follows the outline.",
                  0, "none", "Before, no outline", "infrared view", "the real fire happened anyway")

def s_draw():
    seq = json.loads((RAW / "draw.json").read_text()); outs = np.load(RAW / "draw_out.npy").astype(np.float32)
    masks = np.load(RAW / "draw_mask.npy"); x = np.load(RAW / "draw_in.npy"); n = len(seq) + 45
    base_ir = ir(x)
    def frame(i):
        k = min(i, len(seq) - 1)
        im = canvas(); d = ImageDraw.Draw(im)
        header(d, "3. A fire you make up", "Grow a made-up fire on tile #8. Small fires barely register: Anvil draws a burn scar only once the fire covers most of the tile, because it learned from large burns.")
        share = masks[k].mean()
        panels(im, [(outlined(base_ir, masks[k]), "Before + your fire", f"covers {round(100 * share)}% of the tile"),
                    (ir(outs[k]), "Anvil's after image", "infrared view, synthetic"), (tc(outs[k]), "Anvil's after image", "true color, synthetic")])
        text(d, (120, 940), "Infrared view: plants show green, burn scars red-brown.", serif(28), MUTED)
        footer(d); return im
    return frame, n

def s_tiles():
    meta = {t["id"]: t for t in json.loads((SITE / "assets" / "data.json").read_text())["tiles"]}
    ids = [4, 13, 24]; per = 2.6 * FPS; xf = 8
    imgs = [scene4("4. Other tiles it never trained on", "More tiles with their real outlines. These were spread by outline coverage, not picked by score.",
                   i, "traced", f"Tile #{i} + outline", f"infrared view, {round(100 * meta[i]['inside_share'])}% inside", "true color, Oct 21, 2020") for i in ids]
    n = int(per * len(ids))
    def frame(i):
        k = int(i // per); j = i - k * per
        if k < len(ids) - 1 and j >= per - xf:
            return Image.blend(imgs[k], imgs[k + 1], (j - (per - xf)) / xf)
        return imgs[min(k, len(ids) - 1)]
    return frame, n

def s_results():
    im = canvas(); d = ImageDraw.Draw(im)
    text(d, (120, 150), "How well does it work?", barlow(76, "Bold"), SHEET)
    rows = [("Pine Gulch", "On tiles it never trained on, error is 40% lower than copying the before image (0.0340 vs 0.0566)."),
            ("A new fire", "On Cameron Peak, a forest fire it never saw, it about ties with copying (0.0469 vs 0.0472)."),
            ("Remember", "Every image is synthetic: a picture of a scenario someone chose, not a forecast.")]
    y = 320
    for lab, s in rows:
        text(d, (120, y), lab, barlow(44, "Bold"), YELLOW)
        yy = y
        for line in wrap(d, s, serif(36), 1300):
            text(d, (460, yy + 4), line, serif(36), SHEET); yy += 52
        y = max(yy, y + 60) + 50
    text(d, (120, 900), "Try it yourself:  owngoldengate.github.io/anvil-terrain", barlow(44, "SemiBold"), INK2)
    text(d, (120, 960), "Pine Gulch scores are on validation tiles that also chose the checkpoint.", serif(26), MUTED)
    return im

SCENES = [("01_title", s_title, 4.0), ("02_inputs", s_inputs, None), ("03_site", s_site, 5.0), ("04_traced", s_traced, 7.0),
          ("05_none", s_none, 6.0), ("06_draw", s_draw, None), ("07_tiles", s_tiles, None), ("08_results", s_results, 8.0)]
