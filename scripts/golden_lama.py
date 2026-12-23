#!/usr/bin/env python3
"""Regenerate the tiny LaMa fixture using PyTorch 2.15.0.

Pass ffc.py from advimman/lama revision
786f5936b27fb3dacd2b1ad799e4de968ea697e7. The test uses the upstream generator
with tiny channels and one residual block, then exercises the production
loader and image/mask API.
"""

import argparse
import ast
import ctypes
import hashlib
import json
from pathlib import Path
import struct

import torch

SOURCE_SHA256 = "1647ce037032e533c777fd1d486c61d3ecc0eee7603b8cb96b23d0deffcaf308"
CLASSES = {
    "FourierUnit",
    "SpectralTransform",
    "FFC",
    "FFC_BN_ACT",
    "FFCResnetBlock",
    "ConcatTupleLayer",
    "FFCResNetGenerator",
}


def reference_generator(source):
    text = source.read_bytes()
    if hashlib.sha256(text).hexdigest() != SOURCE_SHA256:
        raise ValueError("use the pinned upstream ffc.py")
    graph = ast.parse(text)
    classes = [node for node in graph.body if isinstance(node, ast.ClassDef) and node.name in CLASSES]
    env = {
        "torch": torch,
        "nn": torch.nn,
        "F": torch.nn.functional,
        "get_activation": lambda name: {"sigmoid": torch.nn.Sigmoid}[name](),
    }
    exec(compile(ast.Module(body=classes, type_ignores=[]), str(source), "exec"), env)
    return env["FFCResNetGenerator"](
        input_nc=4,
        output_nc=3,
        ngf=2,
        n_downsampling=3,
        n_blocks=1,
        init_conv_kwargs={"ratio_gin": 0, "ratio_gout": 0, "enable_lfu": False},
        downsample_conv_kwargs={"ratio_gin": 0, "ratio_gout": 0, "enable_lfu": False},
        resnet_conv_kwargs={"ratio_gin": 0.75, "ratio_gout": 0.75, "enable_lfu": False},
        add_out_act="sigmoid",
    ).eval()


def tensor_bytes(x):
    x = x.contiguous()
    return ctypes.string_at(x.data_ptr(), x.numel() * x.element_size())


def write_checkpoint(net, path):
    state = {}
    header = {}
    payload = bytearray()
    for name, value in net.state_dict().items():
        if value.dtype == torch.int64:
            value = torch.zeros_like(value)
            dtype = "I64"
        else:
            seed = sum((i + 1) * ord(z) for i, z in enumerate(name))
            q = ((torch.arange(value.numel()) * 13 + seed) % 29 - 14).float().reshape(value.shape)
            if name.endswith(".running_var") or (name.endswith(".weight") and value.ndim == 1):
                value = 1 + q / 64
            else:
                value = q / 128 if value.ndim > 1 else q / 64
            dtype = "F32"
        raw = tensor_bytes(value)
        header[name] = {"dtype": dtype, "shape": list(value.shape), "data_offsets": [len(payload), len(payload) + len(raw)]}
        payload.extend(raw)
        state[name] = value
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * ((-len(blob)) % 8)
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + payload)
    net.load_state_dict(state, strict=True)


def reference_output(net):
    n, h, w = 2, 29, 37
    image = ((torch.arange(n * 3 * h * w, dtype=torch.int32) * 17 + 19) % 251).float().reshape(n, 3, h, w) / 250
    y, x = torch.arange(h).view(h, 1), torch.arange(w).view(1, w)
    region = ((y >= h // 3) & (y < 2 * h // 3) & (x >= w // 4) & (x < 3 * w // 4)) | ((y + 5 >= h) & (x + 9 >= w))
    mask = region.float().reshape(1, 1, h, w).expand(n, 1, h, w)

    def symmetric_index(size):
        q = torch.arange((size + 7) // 8 * 8) % (2 * size)
        return torch.where(q < size, q, 2 * size - 1 - q)

    rows, cols = symmetric_index(h), symmetric_index(w)
    rgb = image.index_select(2, rows).index_select(3, cols)
    padded_mask = mask.index_select(2, rows).index_select(3, cols)
    pred = net(torch.cat([rgb * (1 - padded_mask), padded_mask], dim=1))[:, :, :h, :w]
    return torch.where(mask.bool(), pred, image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream_ffc", type=Path)
    parser.add_argument("--out", type=Path, default=Path("vision/testdata"))
    args = parser.parse_args()
    if torch.__version__.split("+")[0] != "2.15.0":
        raise RuntimeError(f"use PyTorch 2.15.0, got {torch.__version__}")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        net = reference_generator(args.upstream_ffc)
        write_checkpoint(net, args.out / "lama_tiny.safetensors")
        (args.out / "lama_tiny_torch.f32").write_bytes(tensor_bytes(reference_output(net)))


if __name__ == "__main__":
    main()
