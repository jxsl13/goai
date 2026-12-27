#!/usr/bin/env python3
"""Export a trusted Hybrid CLS-v2 register for an opt-in Qwen3 gollama session."""

import argparse
import json
from pathlib import Path
import re
import tempfile


_PROJECTIONS = {
    "q_proj": "attn_q",
    "k_proj": "attn_k",
    "v_proj": "attn_v",
    "o_proj": "attn_output",
}


def projection_name(module):
    match = re.fullmatch(r"model\.layers\.([0-9]+)\.self_attn\.([a-z_]+)", module)
    if not match or match[2] not in _PROJECTIONS:
        raise ValueError(f"unsupported adapter target {module!r}")
    return f"blk.{int(match[1])}.{_PROJECTIONS[match[2]]}.weight"


def retained_tokens(register, vocab):
    # A static export cannot ask the router about individual query symbols.
    decision = register.spill_summary()
    if decision.should_escalate_to_ol or decision.evicted_symbol_count:
        raise ValueError("register needs spill handling, use the original full context")
    tokens = register.hippocampus_token_ids().tolist()
    if not tokens or any(type(t) is not int or not 0 <= t < vocab for t in tokens):
        raise ValueError("empty or invalid retained prefix")
    return tokens


def export(register, base, destination):
    """Write a standard LoRA GGUF and its matching prefix into a new directory."""
    import gguf
    import torch

    reader = gguf.GGUFReader(base)
    if reader.fields["general.architecture"].contents() != "qwen3":
        raise ValueError("only dense Qwen3 GGUFs are supported")
    shapes = {t.name: tuple(map(int, t.shape)) for t in reader.tensors}
    tokens = retained_tokens(register, shapes["token_embd.weight"][1])
    factors = register.neocortex.unpack(device=torch.device("cpu"), dtype=torch.float32)
    if not factors:
        raise ValueError("no learned adapter, use the retained tokens directly")

    # The upstream unpacker has applied the scale to B. GoAI uses unit
    # scale when adapter.lora.alpha is absent. Qwen3 keeps HF Q/K row order.
    tensors = {}
    for module, (a, b) in factors.items():
        name = projection_name(module)
        if (a.ndim != 2 or b.ndim != 2 or a.shape[0] == 0 or a.shape[0] != b.shape[1]
                or shapes.get(name) != (a.shape[1], b.shape[0])):
            raise ValueError(f"incompatible factors for {name}")
        for suffix, value in ((".lora_a", a), (".lora_b", b)):
            if name + suffix in tensors or not torch.isfinite(value).all():
                raise ValueError(f"duplicate or nonfinite factor for {name}")
            tensors[name + suffix] = value.detach().contiguous().numpy()

    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        folder = Path(temp)
        writer = gguf.GGUFWriter(folder / "adapter.gguf", "qwen3")
        try:
            writer.add_type("adapter")
            writer.add_string("adapter.type", "lora")
            for name, value in sorted(tensors.items()):
                writer.add_tensor(name, value)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()
        (folder / "prefix.json").write_text(json.dumps(tokens) + "\n", encoding="utf-8")
        folder.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("register", type=Path)
    parser.add_argument("base", type=Path, help="matching Qwen3 GGUF")
    parser.add_argument("destination", type=Path, help="new directory for the adapter and prefix")
    parser.add_argument(
        "--repo-id", required=True, help="expected namespace, empty for an unnamed register"
    )
    parser.add_argument("--key-file", type=Path, help="raw bytes of the upstream isolation key")
    args = parser.parse_args()
    from hybrid_cls_v2 import CLSV2Register

    key = args.key_file.read_bytes() if args.key_file else None
    register = CLSV2Register.deserialize(
        args.register.read_bytes(), expected_repo_id=args.repo_id, hmac_key=key
    )
    export(register, args.base, args.destination)


if __name__ == "__main__":
    main()
