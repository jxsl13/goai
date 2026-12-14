#!/usr/bin/env python3
"""grid_sample torch-parity golden for backend.OpGridSample (ops.GridSample).

Runs torch.nn.functional.grid_sample(mode="bilinear", padding_mode="zeros") in
float64 for align_corners False and True. Grids include points outside
[-1, 1], the exact corners and pixel-aligned points, and one input has a
single row so a whole axis is degenerate.

Writes ops/testdata/grid_sample_torch.npz:
  x_<case>, grid_<case>     input [N,C,H,W] and grid [N,Ho,Wo,2]
  y_<case>_ac<0|1>          the sampled output for align_corners False / True

Run:
  .venv/bin/python scripts/golden_grid_sample.py
"""

import os

import numpy as np
import torch
import torch.nn.functional as F

torch.manual_seed(1989)
out = {}


def add(name, x, grid):
    out["x_" + name] = x.numpy()
    out["grid_" + name] = grid.numpy()
    for ac in (False, True):
        y = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=ac)
        out[f"y_{name}_ac{int(ac)}"] = y.numpy()


x = torch.randn(2, 3, 5, 7, dtype=torch.float64)
add("random", x, torch.rand(2, 4, 6, 2, dtype=torch.float64) * 2.6 - 1.3)
corners = torch.tensor([-1.0, -1 + 1 / 7, -1 + 2 / 7, 0.0, 1 - 1 / 7, 1.0], dtype=torch.float64)
gx, gy = torch.meshgrid(corners, corners, indexing="xy")
add("aligned", x, torch.stack([gx, gy], dim=-1)[None].expand(2, -1, -1, -1).contiguous())
add("row", torch.randn(1, 2, 1, 4, dtype=torch.float64), torch.rand(1, 3, 5, 2, dtype=torch.float64) * 2.4 - 1.2)

path = os.path.join(os.path.dirname(__file__), "..", "ops", "testdata", "grid_sample_torch.npz")
np.savez(path, **out)
print("wrote", path, len(out), "arrays")
