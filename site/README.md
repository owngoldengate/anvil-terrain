# How the website is built

1. `Anvil_Site_Export.ipynb` (run in Colab, where the data lives) renders the slides and best-case
   images and packs 12 validation tiles into `My Drive/anvil_colab/site_export/` as two zips.
2. `render_slide8.py` draws slide 8 without the held-out Cameron Peak result.
3. `python assemble_site.py EXPORT_DIR ../docs build/slide_8_site.png` writes the site into `docs/`
   (it needs `build/best.pt` and `build/anvil_unet.onnx`, the ONNX export of the same checkpoint,
   and onnxruntime-web 1.20.1 from npm).

The page source is in `www/`. The demo runs the ONNX model in the browser with onnxruntime-web
(single-threaded WebAssembly) and checks its output against the notebook's own output for each tile.
