"""Builds Anvil_Site_Export.ipynb: renders the website's slides, selected examples and demo tiles
from the real Pine Gulch data and the unet_terrain_v3 checkpoints, inside Colab (where the data is).

It reuses the walkthrough's own cells (setup, settings, Step 2, Step 4, Step 5, slide deck) and adds
one export cell. It does not train, does not run Step 10, and writes only to anvil_colab/site_export.
"""
import json
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
src = nbf.read(HERE.parent / "colab" / "Anvil_Walkthrough.ipynb", as_version=4)
text = lambda c: "".join(c["source"]) if isinstance(c["source"], list) else c["source"]

def find(prefix):
    for c in src.cells:
        if text(c).lstrip().startswith(prefix):
            return c
    raise KeyError(prefix)

cells = [nbf.v4.new_markdown_cell(
    "# Anvil website export\n"
    "Renders the website's slides, selected examples and demo tiles from the real data and the trained "
    "model (`runs/unet_terrain_v3`). It doesn't train, doesn't run Step 10, and only writes "
    "`My Drive/anvil_colab/site_export/`. **Runtime → Run all**, then connect Google Drive when asked.")]
for prefix in ("%%writefile anvil_data.py", "import os, sys, json, time, math, random", "SEED = 0",
               "def get_pair(fire_key, size_m, center=None):", "def to_model(b):", "class Block(nn.Module):",
               "#@title Slide deck"):
    c = find(prefix)
    cells.append(nbf.v4.new_code_cell(text(c)))

cells.append(nbf.v4.new_code_cell(r'''
# ---- Export for the website -------------------------------------------------------------
import io, zipfile, json, matplotlib
assert DEMO_MODEL is not None, "best.pt not found in " + str(RUN_DIR)
OUT = PROJECT_DIR / "site_export"; OUT.mkdir(parents=True, exist_ok=True)
media = zipfile.ZipFile(OUT / "site_media.zip", "w", zipfile.ZIP_DEFLATED)
tilezip = zipfile.ZipFile(OUT / "site_tiles.zip", "w", zipfile.ZIP_DEFLATED)

def grab(name, dpi=110):
    buf = io.BytesIO(); plt.gcf().savefig(buf, format="png", dpi=dpi, facecolor="white"); plt.close("all")
    media.writestr(name, buf.getvalue()); return name

# 1) Slides. Slide 8's last bullet is about Cameron Peak; render two versions so the site can
#    choose (Owen decides whether to show the held-out result).
_real_show = plt.show
names = []
for k, f in enumerate(SLIDES):
    plt.show = lambda *a, **kw: None
    f(); names.append(grab(f"slides/slide_{k + 1}.png"))
plt.show = _real_show
ev = RUN_DIR / "unseen_eval.json"
cameron = json.loads(ev.read_text()) if ev.exists() else None

# 2) Selected examples: the validation tiles where Anvil beat copying by the most (same rule as the gallery).
def tile_rgb(t):            # (6,H,W) scaled 0-1 -> uint8 RGB, same stretch as the notebook (x 0.6 x 3.5)
    a = np.clip(np.stack([t[2], t[1], t[0]], -1) * 2.1, 0, 1)
    return (a * 255).round().astype(np.uint8)

from PIL import Image
def png(arr):
    b = io.BytesIO(); Image.fromarray(arr).save(b, format="PNG", optimize=True); return b.getvalue()

rows = []
with torch.no_grad():
    for i in range(len(Xva)):
        x, y, v = Xva[i:i+1].to(device), Yva[i:i+1].to(device), Vva[i:i+1].to(device); b = x[:, 6:7]
        share = float(b.mean())
        c_in = float(masked_l1(copy_baseline(x), y, v, b)) if share > 0 else float("nan")
        m_in = float(masked_l1(DEMO_MODEL(x), y, v, b)) if share > 0 else float("nan")
        c_all = float(masked_l1(copy_baseline(x), y, v, torch.ones_like(b)))
        m_all = float(masked_l1(DEMO_MODEL(x), y, v, torch.ones_like(b)))
        rows.append({"i": i, "inside_share": share, "copy_inside": c_in, "model_inside": m_in,
                     "copy_all": c_all, "model_all": m_all})
ranked = sorted([r for r in rows if r["inside_share"] >= 0.2 and r["copy_inside"] > 0],
                key=lambda r: 1 - r["model_inside"] / r["copy_inside"], reverse=True)
selected = ranked[:4]
with torch.no_grad():
    for k, r in enumerate(selected):
        x = Xva[r["i"]:r["i"]+1].to(device)
        media.writestr(f"examples/ex{k + 1}_before.png", png(tile_rgb(x[0, :6].cpu().numpy())))
        media.writestr(f"examples/ex{k + 1}_mask.png", png((x[0, 6].cpu().numpy() > 0.5).astype(np.uint8) * 255))
        media.writestr(f"examples/ex{k + 1}_anvil.png", png(tile_rgb(DEMO_MODEL(x)[0].clamp(0, 1).cpu().numpy())))
        media.writestr(f"examples/ex{k + 1}_real.png", png(tile_rgb(Yva[r["i"]].numpy())))

# 3) Demo tiles: the demo's opening tile (selected: best partly-outlined tile) plus tiles evenly
#    spaced by outline share, NOT chosen by score. Inputs as float16 for the in-browser model.
pick = _edge_val()
by_share = sorted(rows, key=lambda r: r["inside_share"])
even = [by_share[round(q * (len(by_share) - 1))]["i"] for q in np.linspace(0, 1, 11)]
demo_ids = [pick] + [i for i in dict.fromkeys(even) if i != pick]
demo = []
with torch.no_grad():
    for i in demo_ids:
        x = Xva[i:i+1]
        tilezip.writestr(f"tiles/t{i}.f16", x[0].numpy().astype(np.float16).tobytes())
        tilezip.writestr(f"tiles/t{i}_real.png", png(tile_rgb(Yva[i].numpy())))
        p_torch = DEMO_MODEL(x.to(device))[0].cpu().numpy()      # reference output, to check the browser model
        tilezip.writestr(f"tiles/t{i}_ref.f16", p_torch.astype(np.float16).tobytes())
        r = next(r for r in rows if r["i"] == i)
        demo.append({"id": i, "selected": i == pick, "inside_share": r["inside_share"],
                     "valid_share": float(Vva[i].float().mean())})

meta = {"data_spec": DATA_SPEC, "best_step": DEMO_CK.get("step"), "val": DEMO_VAL, "copy_val": baseline_val,
        "n_val_tiles": len(Xva), "n_train_tiles": len(Xtr), "tile_px": int(Xva.shape[-1]),
        "slides": names, "selected_examples": selected, "demo_tiles": demo, "cameron_peak": cameron,
        "history": FULL_HISTORY}
tilezip.writestr("demo_tiles.json", json.dumps(meta, indent=1))
media.writestr("meta.json", json.dumps(meta, indent=1))
media.close(); tilezip.close()
for z in ("site_media.zip", "site_tiles.zip"):
    print(z, round((OUT / z).stat().st_size / 1e6, 2), "MB")
print("Validation:", {k: round(v, 4) for k, v in DEMO_VAL.items()}, "| copy:", {k: round(v, 4) for k, v in baseline_val.items()})
print("Demo tiles:", demo_ids, "| selected examples:", [r["i"] for r in selected])
'''))

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}}
out = HERE / "Anvil_Site_Export.ipynb"
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")
