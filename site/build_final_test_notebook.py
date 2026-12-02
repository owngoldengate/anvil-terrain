"""Builds Anvil_Final_Test.ipynb: runs the walkthrough's Step 10 (Cameron Peak, the reserved fire)
unchanged with the unet_terrain_v3 best checkpoint, then saves the scores and a few labeled example
tiles for the website to My Drive/anvil_colab/site_export/cameron_final.zip.

It reuses the walkthrough's own cells (setup, settings, data, tiles, model, Step 10). It does not
train and does not change any checkpoint.
"""
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
src = nbf.read(HERE.parent / "colab" / "Anvil_Walkthrough.ipynb", as_version=4)
text = lambda c: "".join(c["source"]) if isinstance(c["source"], list) else c["source"]

def find(prefix):
    for c in src.cells:
        if text(c).lstrip().startswith(prefix):
            return text(c)
    raise KeyError(prefix)

cells = [nbf.v4.new_markdown_cell(
    "# Anvil final test: Cameron Peak\n"
    "Runs the walkthrough's **Step 10** unchanged on the reserved fire, with the trained model "
    "`runs/unet_terrain_v3/best.pt`, then saves the scores and example tiles for the website to "
    "`My Drive/anvil_colab/site_export/cameron_final.zip`. It does not train or change the model. "
    "**Runtime → Run all**, then connect Google Drive when asked.")]
for prefix in ("%%writefile anvil_data.py", "import os, sys, json, time, math, random", "SEED = 0",
               "def get_pair(fire_key, size_m, center=None):", "def show_pair(pair",
               "def to_model(b):", "class Block(nn.Module):"):
    cells.append(nbf.v4.new_code_cell(find(prefix)))

lm = find("def load_model(path):")
cells.append(nbf.v4.new_code_cell(lm.split("\n\nif not (RUN_DIR")[0]))   # just the loader
cells.append(nbf.v4.new_markdown_cell("## Step 10 (unchanged from the walkthrough)"))
cells.append(nbf.v4.new_code_cell(find('UNSEEN_FIRE = "cameron_peak_2020"')))

cells.append(nbf.v4.new_code_cell(r'''
# ---- Save the final-test results for the website ------------------------------------------
import io, zipfile
from PIL import Image
assert "ut" in globals(), "Step 10 didn't score (see the message above)."
OUT = PROJECT_DIR / "site_export"; OUT.mkdir(parents=True, exist_ok=True)
z = zipfile.ZipFile(OUT / "cameron_final.zip", "w", zipfile.ZIP_DEFLATED)

def tile_rgb(t):            # (6,H,W) scaled 0-1 -> uint8 RGB, same stretch as the website
    a = np.clip(np.stack([t[2], t[1], t[0]], -1) * 2.1, 0, 1)
    return (a * 255).round().astype(np.uint8)
def png(arr):
    b = io.BytesIO(); Image.fromarray(arr).save(b, format="PNG", optimize=True); return b.getvalue()

rows = []
with torch.no_grad():
    for i in range(len(ut[0])):
        x, y, v = ut[0][i:i+1].to(device), ut[1][i:i+1].to(device), ut[2][i:i+1].to(device); b = x[:, 6:7]
        share = float(b.mean()); p = late(x); c = copy_baseline(x)
        r = {"i": i, "inside_share": share,
             "model_all": float(masked_l1(p, y, v)), "copy_all": float(masked_l1(c, y, v))}
        if share > 0:
            r["model_inside"] = float(masked_l1(p, y, v, b)); r["copy_inside"] = float(masked_l1(c, y, v, b))
        rows.append(r)
beats_all = float(np.mean([r["model_all"] < r["copy_all"] for r in rows]))
ins = [r for r in rows if "model_inside" in r]
beats_in = float(np.mean([r["model_inside"] < r["copy_inside"] for r in ins])) if ins else float("nan")

# Example tiles: best, middle and worst (model vs copying, inside the perimeter) among tiles that
# are at least 20% inside it. Labeled as such on the site; not hand-picked.
cand = sorted([r for r in ins if r["inside_share"] >= 0.2], key=lambda r: r["model_inside"] / r["copy_inside"])
picks = {"best": cand[0], "middle": cand[len(cand) // 2], "worst": cand[-1]} if cand else {}
with torch.no_grad():
    for lab, r in picks.items():
        x = ut[0][r["i"]:r["i"]+1].to(device)
        z.writestr(f"cameron/{lab}_before.png", png(tile_rgb(x[0, :6].cpu().numpy())))
        z.writestr(f"cameron/{lab}_mask.png", png((x[0, 6].cpu().numpy() > 0.5).astype(np.uint8) * 255))
        z.writestr(f"cameron/{lab}_anvil.png", png(tile_rgb(late(x)[0].clamp(0, 1).cpu().numpy())))
        z.writestr(f"cameron/{lab}_real.png", png(tile_rgb(ut[1][r["i"]].numpy())))

# Whole-area overview: before and real after, with the perimeter, downsampled.
def area_rgb(b):
    t = to_model(b); return tile_rgb(t)[::4, ::4]
z.writestr("cameron/area_before.png", png(area_rgb(unseen["pre"])))
z.writestr("cameron/area_after.png", png(area_rgb(unseen["post"])))
z.writestr("cameron/area_mask.png", png((scenario[::4, ::4] > 0.5).astype(np.uint8) * 255))

man = unseen["manifest"]
result = {"fire": UNSEEN_FIRE, "task": "conditional synthesis given the official perimeter",
          "checkpoint": str(RUN_DIR / "best.pt"), "best_step": torch.load(RUN_DIR / "best.pt", map_location="cpu", weights_only=False).get("step"),
          "data_spec": DATA_SPEC, "perimeter_source": perimeter_source, "tiles": len(ut[0]),
          "inside_share_area": float(scenario.mean()), "model": res_model, "copy_baseline": res_copy,
          "share_tiles_model_beats_copy_all": beats_all, "share_tiles_model_beats_copy_inside": beats_in,
          "picks": picks, "per_tile": rows,
          "manifest": json.loads(json.dumps({k: v for k, v in man.items() if k != "grid"}, default=str))}
z.writestr("cameron_final.json", json.dumps(result, indent=1))
z.close()
print("Saved", OUT / "cameron_final.zip", round((OUT / "cameron_final.zip").stat().st_size / 1e6, 2), "MB")
print("Model beats copying on", f"{beats_all:.0%}", "of tiles overall and", f"{beats_in:.0%}", "inside the perimeter")
print("Dates:", {k: v for k, v in result["manifest"].items() if "date" in k.lower() or "datetime" in k.lower()})
'''))

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}}
out = HERE / "Anvil_Final_Test.ipynb"
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")
