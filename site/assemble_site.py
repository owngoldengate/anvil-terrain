"""Assemble the website (docs/ for GitHub Pages) from the Colab export zips.

    python assemble_site.py EXPORT_DIR OUT_DIR

EXPORT_DIR holds site_media.zip and site_tiles.zip from Anvil_Site_Export.ipynb.
Optional 4th argument: cameron_final.zip from Anvil_Final_Test.ipynb (the final test on Cameron
Peak). Its numbers and one example tile go on the "final test" slide; without it the slide is empty.
"""
import io, json, shutil, sys, zipfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SLIDE_ALTS = [
    "Can a model learn what a burned landscape looks like? Before (Oct 2019) and after (Oct 21, 2020) images of the Pine Gulch fire area.",
    "Infrared makes the burn obvious: natural color, infrared false color, and the drop in a burn index between the two dates.",
    "The task, conditional synthesis: inputs are the before image and the burn outline plus terrain; the target is the real image about four weeks after containment.",
    "The model: a small U-Net built from scratch, about a million weights starting from random values.",
    "The bar to beat: error of copying the before image versus Anvil, inside and outside the outline, on Pine Gulch validation tiles that also chose the checkpoint.",
    "Training curve: validation error over 2,000 steps, lowest at step 700; the copy baseline shown as a dashed line.",
    "What the model learns over time: a selected validation tile before, early in training, after training, and the real after image.",
    "What Anvil can and can't do: every image is synthetic; it is conditional; it sees terrain but not wind, fuel or weather; trained on one fire; its after is about four weeks after containment; Pine Gulch scores also chose the checkpoint; on a new fire, Cameron Peak, it about ties with copying.",
    "Live demo next, then selected examples.",
]


def outline_overlay(before_png: bytes, mask_png: bytes, tint: bool = True) -> bytes:
    """Before image with a see-through yellow fill and edge for the hero and best cases."""
    b = np.asarray(Image.open(io.BytesIO(before_png)).convert("RGB")).astype(np.float32)
    m = np.asarray(Image.open(io.BytesIO(mask_png)).convert("L")) > 127
    out = b.copy()
    if m.mean() > 0.98:                      # whole tile inside: a tint would hide the picture
        buf = io.BytesIO(); Image.fromarray(b.astype(np.uint8)).save(buf, "PNG", optimize=True); return buf.getvalue()
    if tint:
        out[m] = out[m] * 0.72 + np.array([255, 217, 0]) * 0.28
    edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = False
    out[edge] = [255, 230, 0]
    buf = io.BytesIO(); Image.fromarray(out.clip(0, 255).astype(np.uint8)).save(buf, "PNG", optimize=True)
    return buf.getvalue()


def after_label(r: dict) -> str | None:
    import datetime as dt
    try:
        d = dt.date.fromisoformat(r["manifest"]["post"]["datetime"][:10])
    except (KeyError, TypeError, ValueError):
        return None
    return f"the following summer ({d.strftime('%b')} {d.day}, {d.year}, about 8 months after containment)"


def cameron_block(zpath: Path, a: Path) -> dict:
    """Numbers and the middle-ranked example tile from the final test, for data.json."""
    z = zipfile.ZipFile(zpath); r = json.loads(z.read("cameron_final.json"))
    (a / "cameron").mkdir(parents=True, exist_ok=True)
    lab = "middle"
    (a / "cameron" / "before_perimeter.png").write_bytes(outline_overlay(z.read(f"cameron/{lab}_before.png"), z.read(f"cameron/{lab}_mask.png"), tint=False))
    for kind in ("anvil", "real"):
        (a / "cameron" / f"{kind}.png").write_bytes(z.read(f"cameron/{lab}_{kind}.png"))
    m, c = r["model"], r["copy_baseline"]
    gain = lambda k: 1 - m[k] / c[k]
    word = lambda g: f"{abs(g):.0%} {'lower' if g > 0 else 'higher'}"
    if abs(gain("all")) < 0.02:
        verdict = f"about a tie with copying ({m['all']:.4f} vs {c['all']:.4f} overall)."
    else:
        verdict = f"overall error {word(gain('all'))} than copying ({m['all']:.4f} vs {c['all']:.4f})."
    verdict = verdict[:-1] + f"; Anvil is better on only {r['share_tiles_model_beats_copy_all']:.0%} of tiles."
    pick = r["picks"][lab]
    return {"tiles": r["tiles"], "model": m, "copy": c, "verdict": verdict[0].upper() + verdict[1:],
            "after_label": after_label(r), "perimeter_source": r["perimeter_source"],
            "share_beats_all": r["share_tiles_model_beats_copy_all"],
            "share_beats_inside": r["share_tiles_model_beats_copy_inside"],
            "example": {"id": pick["i"], "before": "assets/cameron/before_perimeter.png",
                        "anvil": "assets/cameron/anvil.png", "real": "assets/cameron/real.png"},
            "caption": (f"A typical tile: the middle of {len([1 for t in r['per_tile'] if t.get('inside_share', 0) >= 0.2])} tiles "
                        f"at least 20% inside the perimeter, ranked by Anvil vs copying"
                        f"{'; the whole tile is inside the perimeter' if pick['inside_share'] > 0.98 else ''}. "
                        f"Anvil {pick['model_inside']:.4f} vs copying {pick['copy_inside']:.4f} on this tile.")}


def main(export_dir: Path, out: Path, slide8: Path | None = None, cameron: Path | None = None):
    media = zipfile.ZipFile(export_dir / "site_media.zip"); tilez = zipfile.ZipFile(export_dir / "site_tiles.zip")
    meta = json.loads(media.read("meta.json"))
    a = out / "assets"
    for d in ("slides", "examples", "tiles", "model", "ort"):
        (a / d).mkdir(parents=True, exist_ok=True)
    for page in ("index.html", "read.html"):
        shutil.copy(HERE / "www" / page, out / page)
    for f in ("site.css", "deck.css", "site.js", "deck.js", "demo.js", "favicon.svg"):
        shutil.copy(HERE / "www" / "assets" / f, a / f)
    (out / ".nojekyll").write_text("")
    if (HERE / "www" / "assets" / "video").exists():
        shutil.copytree(HERE / "www" / "assets" / "video", a / "video", dirs_exist_ok=True)
    shutil.copy(HERE / "build" / "anvil_unet.onnx", a / "model" / "anvil_unet.onnx")
    for f in ("ort.wasm.min.js", "ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs"):
        shutil.copy(Path("/tmp/ortw/node_modules/onnxruntime-web/dist") / f, a / "ort" / f)

    slides = []
    for k, name in enumerate(meta["slides"]):
        dst = f"assets/slides/slide_{k + 1}.png"
        if k == 7 and slide8 is not None:          # Cameron Peak line removed; see render_slide8.py
            shutil.copy(slide8, out / dst)
        else:
            (out / dst).write_bytes(media.read(name))
        slides.append({"src": dst, "alt": SLIDE_ALTS[k] if k < len(SLIDE_ALTS) else f"Slide {k + 1}"})

    examples = []
    for k, r in enumerate(meta["selected_examples"]):
        p = f"examples/ex{k + 1}"
        before = outline_overlay(media.read(f"{p}_before.png"), media.read(f"{p}_mask.png"))
        (a / "examples" / f"ex{k + 1}_before_outline.png").write_bytes(before)
        for kind in ("anvil", "real"):
            (a / "examples" / f"ex{k + 1}_{kind}.png").write_bytes(media.read(f"{p}_{kind}.png"))
        examples.append({"id": r["i"], "whole_tile_inside": r["inside_share"] > 0.98, "gain": 1 - r["model_inside"] / r["copy_inside"],
                         "before": f"assets/examples/ex{k + 1}_before_outline.png",
                         "anvil": f"assets/examples/ex{k + 1}_anvil.png", "real": f"assets/examples/ex{k + 1}_real.png"})

    tiles = []
    for t in meta["demo_tiles"]:
        i = t["id"]
        for suf in ("", "_ref"):
            (a / "tiles" / f"t{i}{suf}.f16").write_bytes(tilez.read(f"tiles/t{i}{suf}.f16"))
        (a / "tiles" / f"t{i}_real.png").write_bytes(tilez.read(f"tiles/t{i}_real.png"))
        tiles.append({"id": i, "selected": t["selected"], "inside_share": t["inside_share"],
                      "src": f"assets/tiles/t{i}.f16", "ref": f"assets/tiles/t{i}_ref.f16", "real": f"assets/tiles/t{i}_real.png"})

    hero = next(t for t in meta["demo_tiles"] if t["selected"])
    x = np.frombuffer(tilez.read(f"tiles/t{hero['id']}.f16"), np.float16).astype(np.float32).reshape(11, meta["tile_px"], meta["tile_px"])
    import torch, sys
    sys.path.insert(0, str(HERE.parent / "sites")); import anvil_sites as S
    ck = torch.load(HERE / "build" / "best.pt", map_location="cpu", weights_only=False)
    assert ck["config"]["data_spec"] == meta["data_spec"], "best.pt is not the exported model"
    net = S.TinyUNet(); net.load_state_dict(ck["model"]); net.eval()
    with torch.no_grad():
        y = net(torch.tensor(x)[None])[0].clamp(0, 1).numpy()
    rgb = lambda t: (np.clip(np.stack([t[2], t[1], t[0]], -1) * 2.1, 0, 1) * 255).round().astype(np.uint8)
    pngb = lambda arr: (lambda b: (Image.fromarray(arr).save(b, "PNG", optimize=True), b.getvalue())[1])(io.BytesIO())
    (a / "examples" / "hero_before_outline.png").write_bytes(outline_overlay(pngb(rgb(x[:6])), pngb(((x[6] > 0.5) * 255).astype(np.uint8)), tint=False))
    (a / "examples" / "hero_anvil.png").write_bytes(pngb(rgb(y)))
    site_hero = {"id": hero["id"], "inside_share": hero["inside_share"]}

    site = {"hero": site_hero, "tile_px": meta["tile_px"], "best_step": meta["best_step"], "val": meta["val"], "copy_val": meta["copy_val"],
            "n_val_tiles": meta["n_val_tiles"], "slides": slides, "examples": examples, "tiles": tiles}
    if cameron is not None:
        site["cameron"] = cameron_block(cameron, a)
    (a / "data.json").write_text(json.dumps(site, indent=1))
    print(f"site at {out}: {len(slides)} slides, {len(examples)} examples, {len(tiles)} demo tiles")


if __name__ == "__main__":
    s8 = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    cp = Path(sys.argv[4]) if len(sys.argv) > 4 else None
    main(Path(sys.argv[1]), Path(sys.argv[2]), s8, cp)
