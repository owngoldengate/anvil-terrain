"""
Runs Anvil_Walkthrough.ipynb in test mode (synthetic data, CPU, tiny step counts) and checks:

1. The whole notebook runs end to end; the one-tile overfit check passes, judged on the
   loss after the LAST update (Codex fix 2).
2. Step 2 downloads only the pilot; the training area is fetched in Step 4, so it can't
   block inspection (Codex request).
3. Synthetic data is cached only under data/synthetic, never under the real-data folder,
   and a second session reuses the validated cache.
4. An interrupted-then-resumed run ends with bit-identical weights and loss history to an
   uninterrupted run (resume uses the CPU generator state, Codex fix 3; CPU only here).
5. An empty validation split stops training with an error instead of a 0.0 "perfect" score
   (Codex fix 1).
6. Step 10 scores only with an independent perimeter outline, labels the task as conditional
   synthesis, and refuses to score when no perimeter is available (Codex request).

Run from the colab/ folder:  python tests/test_notebook.py
"""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import nbformat
import torch
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

HERE = Path(__file__).resolve().parents[1]
NB = HERE / "Anvil_Walkthrough.ipynb"
ENV_KEYS = ("ANVIL_TEST_MODE", "ANVIL_PROJECT_DIR", "ANVIL_RUN_NAME", "ANVIL_SESSION_STEP_LIMIT",
            "ANVIL_TEST_NO_PERIMETER", "ANVIL_TEST_EMPTY_VAL")


def run(project_dir: Path, upto_heading=None, **flags):
    """Execute the notebook (or its cells before a markdown heading) with test env vars."""
    env = {"ANVIL_TEST_MODE": "1", "ANVIL_PROJECT_DIR": str(project_dir), "ANVIL_RUN_NAME": "test_run"}
    env.update({k: str(v) for k, v in flags.items()})
    old = {k: os.environ.get(k) for k in ENV_KEYS}
    for k in ENV_KEYS:
        os.environ.pop(k, None)
    os.environ.update(env)
    work = project_dir.parent / f"work_{project_dir.name}"   # %%writefile anvil_data.py lands here
    work.mkdir(parents=True, exist_ok=True)
    try:
        nb = nbformat.read(NB, as_version=4)
        if upto_heading:
            cut = next(i for i, c in enumerate(nb.cells)
                       if c.cell_type == "markdown" and c.source.startswith(upto_heading))
            nb.cells = nb.cells[:cut]
        NotebookClient(nb, timeout=900, kernel_name="python3",
                       resources={"metadata": {"path": str(work)}}).execute()
        return nb
    finally:
        for k, v in old.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def text_of(nb) -> str:
    out = []
    for c in nb.cells:
        for o in c.get("outputs", []):
            if o.get("output_type") == "stream":
                out.append(o["text"])
            elif o.get("output_type") in ("execute_result", "display_data") and "text/plain" in o.get("data", {}):
                out.append(o["data"]["text/plain"])
    return "\n".join(out)


def images_of(nb) -> int:
    return sum(1 for c in nb.cells for o in c.get("outputs", []) if "image/png" in o.get("data", {}))


def main():
    tmp = Path(tempfile.mkdtemp(prefix="anvil_nb_test_"))
    results = []
    try:
        a, b, p, e = tmp / "uninterrupted", tmp / "interrupted", tmp / "pilot_only", tmp / "empty_val"

        # --- 2. Steps 1-3 only: the pilot is downloaded, the training area is not.
        run(p, upto_heading="## Step 4")
        files = sorted(x.name for x in (p / "data" / "synthetic").glob("*.npz"))
        assert len(files) == 1 and files[0].startswith("pine_gulch_2020_1280m_"), files
        results.append("Steps 1-3 fetch only the pilot (training area deferred to Step 4)")

        # --- 1, 3, 6. Full uninterrupted run.
        nb_a = run(a)
        ta = text_of(nb_a)
        assert "PASS: the model can memorize one tile" in ta, "overfit check did not pass"
        assert "(final weights)" in ta, "overfit check is not judged on the final weights"
        assert "Training finished." in ta
        assert (a / "runs/test_run/best.pt").exists() and "that version (best.pt) is used from here on" in ta
        assert not (a / "data" / "earth_search").exists(), "synthetic run wrote into the real-data cache"
        assert len(list((a / "data" / "synthetic").glob("*.npz"))) == 3, "expected pilot, training area, unseen fire"
        ev = json.loads((a / "runs/test_run/unseen_eval.json").read_text())
        assert ev["task"] == "conditional synthesis" and ev["outline_independent_of_target"] is True
        assert ev["scenario_outline_source"].startswith("file synthetic_unseen_fire.geojson"), ev
        assert "task: conditional synthesis given the official perimeter" in ta
        nimg = images_of(nb_a)
        # 9 lesson plots + 9 slides + 3 live-demo scenarios + 1 gallery (widget-captured copies may add more)
        assert nimg >= 22, f"expected at least 22 plots, got {nimg}"
        assert "Demo model: best model" in ta, "presentation did not load the trained model"
        assert "needs a trained model" not in ta
        results.append(f"full run: {len(nb_a.cells)} cells, {nimg} plots (incl. 9 slides, 3 live-demo scenarios, gallery), overfit PASS on final weights")
        results.append("synthetic data cached only in data/synthetic; nothing in data/earth_search")
        results.append("Step 10 scored with an independent perimeter file, labeled conditional synthesis")

        # --- 4. Interrupted at step 25, then resumed; also: no perimeter -> scoring refused.
        tb1 = text_of(run(b, ANVIL_SESSION_STEP_LIMIT=25))
        assert "Simulated disconnect at step 25" in tb1
        assert "Training not finished" in tb1 and "Finish training (Step 8) first." in tb1
        assert not (b / "runs/test_run/final.pt").exists()

        # A checkpoint from different training data must never be resumed.
        c = tmp / "stale_ckpt"; shutil.copytree(b, c)
        ck = torch.load(c / "runs/test_run/latest.pt", weights_only=False)
        ck["config"]["data_spec"] = "someotherdata"; torch.save(ck, c / "runs/test_run/latest.pt")
        try:
            run(c)
            raise AssertionError("resumed from a checkpoint trained on different data")
        except CellExecutionError as err:
            assert "trained on different data" in str(err), str(err)[-400:]
        results.append("a checkpoint from different training data is refused, not resumed")

        shutil.rmtree(b / "perimeters", ignore_errors=True)   # B1 wrote one at Step 10; test the no-perimeter path
        tb2 = text_of(run(b, ANVIL_TEST_NO_PERIMETER=1))
        assert "Reusing cached synthetic data" in tb2, "second session did not reuse the validated cache"
        assert "Resumed from step 20" in tb2, "did not resume from the last checkpoint"
        assert "Training finished." in tb2
        assert "Scored evaluation skipped: no independent perimeter" in tb2
        assert not (b / "runs/test_run/unseen_eval.json").exists(), "scored without a perimeter"

        fa = torch.load(a / "runs/test_run/final.pt", weights_only=False)
        fb = torch.load(b / "runs/test_run/final.pt", weights_only=False)
        assert all(torch.equal(fa["model"][k], fb["model"][k]) for k in fa["model"]), "resumed weights differ"
        assert fa["history"] == fb["history"], "resumed loss history differs"
        results.append("disconnect at step 25 -> resumed from step-20 checkpoint -> identical weights and history (CPU)")
        results.append("second session reused the validated synthetic cache")
        results.append("Step 10 refuses to score when no independent perimeter exists")

        # --- 5. Empty validation split must stop training, not report 0.0.
        try:
            run(e, ANVIL_TEST_EMPTY_VAL=1)
            raise AssertionError("training ran with an empty validation set")
        except CellExecutionError as err:
            assert "Validation has no usable pixels" in str(err), str(err)[-500:]
        assert not (e / "runs/test_run/latest.pt").exists(), "a checkpoint was saved despite empty validation"
        results.append("empty validation split raises an error before any checkpoint is saved")

        print("OK  " + "\nOK  ".join(results))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
