#!/usr/bin/env python3
"""Regenerate small PyTorch fixtures in a temporary directory and compare their tensors."""

import json
from pathlib import Path
import runpy
import shutil
import tempfile

import numpy as np
import torch


def main():
    root = Path(__file__).resolve().parents[1]
    torch.set_num_threads(1)
    suites = {"backwardgrad": "autograd", "gradhook": "autograd", "grid_sample": "ops", "ignoreindex": "nn"}
    report = {"numpy": np.__version__, "torch": torch.__version__, "results": {}}
    with tempfile.TemporaryDirectory() as work:
        temp = Path(work)
        (temp / "scripts").mkdir()
        for test, pkg in suites.items():
            dest = temp / pkg / "testdata"
            dest.mkdir(parents=True, exist_ok=True)
            script = "golden_" + test + ".py"
            shutil.copyfile(root / "scripts" / script, temp / "scripts" / script)
            runpy.run_path(str(temp / "scripts" / script), run_name="__main__")
            (generated,) = dest.glob(test + "*torch.npz")
            exact, elements, max_abs = 0, 0, 0.
            with np.load(generated) as fresh, np.load(root / generated.relative_to(temp)) as committed:
                if set(fresh.files) != set(committed.files):
                    raise ValueError(f"{test}: different tensor names")
                for name in fresh.files:
                    a, b = fresh[name], committed[name]
                    if a.shape != b.shape or a.dtype != b.dtype:
                        raise ValueError(f"{test}/{name}: different shape or dtype")
                    if (test, name) == ("ignoreindex", "loss_all_mean"):
                        if a.size != 1 or not (np.isnan(a).all() and np.isnan(b).all()):
                            raise ValueError("the mean over fully ignored targets must be NaN")
                    elif a.dtype.kind == "f":
                        if not (np.isfinite(a).all() and np.isfinite(b).all()):
                            raise ValueError(f"{test}/{name}: unexpected nonfinite value")
                        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=False)
                        max_abs = max(max_abs, float(np.max(np.abs(a - b), initial=0)))
                    else:
                        np.testing.assert_array_equal(a, b)
                    exact += int(a.tobytes() == b.tobytes())
                    elements += a.size
                report["results"][test] = {"arrays": len(fresh.files), "exact_arrays": exact,
                                           "elements": elements, "max_abs": max_abs}
    print(json.dumps(report))


if __name__ == "__main__":
    main()
