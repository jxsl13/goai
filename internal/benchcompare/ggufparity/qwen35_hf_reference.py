"""Generate independent FP32 teacher-forced logits using installed Transformers Qwen3.5 blocks.

Tested on Qwen3.5-2B-Q4_K_M and Qwen3.6-35B-A3B-UD-Q4_K_M. See README.md.
"""

import argparse
import ctypes
import json
from pathlib import Path

import gguf
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
    Qwen3_5TextConfig,
    Qwen3_5TextRotaryEmbedding,
)
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeDecoderLayer,
    Qwen3_5MoeRMSNorm,
    Qwen3_5MoeTextConfig,
    Qwen3_5MoeTextRotaryEmbedding,
)


# Other Qwen variants can have different RoPE, head ordering or expert layouts.
# (layers, hidden, full Q heads, KV heads, linear K heads, linear V heads, expert count)
TESTED_LAYOUTS = {
    "qwen35": (24, 2048, 8, 2, 16, 16, 0),
    "qwen35moe": (40, 2048, 16, 2, 16, 32, 256),
}
QUANTIZED_TYPES = {"Q4_K", "Q5_K", "Q6_K", "Q8_0"}
WEIGHT_NAMES = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "post_attention_norm.weight",
    "linear_attn.dt_bias": "ssm_dt.bias",
    "linear_attn.A_log": "ssm_a",
    "linear_attn.norm.weight": "ssm_norm.weight",
    "linear_attn.out_proj.weight": "ssm_out.weight",
    "linear_attn.in_proj_qkv.weight": "attn_qkv.weight",
    "linear_attn.in_proj_z.weight": "attn_gate.weight",
    "linear_attn.conv1d.weight": "ssm_conv1d.weight",
    "linear_attn.in_proj_b.weight": "ssm_beta.weight",
    "linear_attn.in_proj_a.weight": "ssm_alpha.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "mlp.gate.weight": "ffn_gate_inp.weight",
    "mlp.shared_expert_gate.weight": "ffn_gate_inp_shexp.weight",
}
for projection in ("gate", "up", "down"):
    WEIGHT_NAMES[f"mlp.{projection}_proj.weight"] = f"ffn_{projection}.weight"
    WEIGHT_NAMES[f"mlp.shared_expert.{projection}_proj.weight"] = f"ffn_{projection}_shexp.weight"


class Weights:
    def __init__(self, path, source, library):
        self.reader = gguf.GGUFReader(path)
        if self.reader.endianess != gguf.GGUFEndian.LITTLE or not np.little_endian:
            raise ValueError("this runner supports little-endian checkpoints and hosts")
        self.tensors = {tensor.name: tensor for tensor in self.reader.tensors}
        self.arch = self.reader.fields["general.architecture"].contents()
        if self.arch not in TESTED_LAYOUTS:
            raise ValueError(f"unsupported GGUF architecture {self.arch!r}")
        self.source = source
        self.native = {}
        if library:
            lib = ctypes.CDLL(str(library.resolve()))
            for dtype in QUANTIZED_TYPES:
                suffix = dtype.lower().replace("_k", "_K")
                fn = getattr(lib, "dequantize_row_" + suffix)
                fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
                fn.restype = None
                self.native[dtype] = fn

    def meta(self, name):
        return self.reader.fields[self.arch + "." + name].contents()

    def get(self, name, first=0, stop=None):
        tensor = self.tensors[name]
        shape = tuple(map(int, tensor.shape[::-1]))
        stop = shape[0] if stop is None else stop
        if not 0 <= first < stop <= shape[0]:
            raise ValueError(f"{name}: invalid weight slice [{first}:{stop}]")
        stride = int(tensor.n_bytes) // shape[0]
        offset = int(tensor.data_offset) + first * stride
        count = (stop - first) * stride
        # Only the current slice is read, even for an expert bank larger than RAM.
        self.source.seek(offset)
        packed = self.source.read(count)
        if len(packed) != count:
            raise EOFError(f"{name}: expected {count} bytes, got {len(packed)}")
        shape = (stop - first, *shape[1:])
        dtype = tensor.tensor_type.name
        if dtype in ("F32", "F16"):
            src = np.frombuffer(packed, dtype="<f4" if dtype == "F32" else "<f2")
            values = src.astype(np.float32, copy=True).reshape(shape)
        elif dtype in self.native:
            block, size = gguf.GGML_QUANT_SIZES[tensor.tensor_type]
            if shape[-1] % block or int(np.prod(shape)) // block * size != count:
                raise ValueError(f"{name}: packed bytes disagree with the quantized shape")
            values = np.empty(shape, dtype=np.float32)
            self.native[dtype](ctypes.c_char_p(packed), values.ctypes.data, values.size)
        elif dtype in QUANTIZED_TYPES:
            # gguf's last axis is bytes per packed tensor row.
            byte_shape = (shape[0], *tensor.data.shape[1:])
            src = np.frombuffer(packed, dtype=np.uint8).reshape(byte_shape)
            values = gguf.dequantize(src, tensor.tensor_type).reshape(shape)
        else:
            raise ValueError(f"{name}: unsupported GGUF weight type {dtype}")
        return torch.from_numpy(values)


def configuration(weights):
    meta = weights.meta
    moe = weights.arch == "qwen35moe"
    layers = meta("block_count")
    hidden = meta("embedding_length")
    heads = meta("attention.head_count")
    kv_heads = meta("attention.head_count_kv")
    k_heads = meta("ssm.group_count")
    v_heads = meta("ssm.time_step_rank")
    expert_count = meta("expert_count") if moe else 0
    layout = (layers, hidden, heads, kv_heads, k_heads, v_heads, expert_count)
    if layout != TESTED_LAYOUTS[weights.arch]:
        raise ValueError(f"untested {weights.arch} block layout {layout}")
    head_dim = meta("attention.key_length")
    linear_dim = meta("ssm.state_size")
    if meta("attention.value_length") != head_dim or meta("ssm.inner_size") != v_heads * linear_dim:
        raise ValueError("unsupported Q/V head dimensions")
    fields = weights.reader.fields
    rope_prefix = weights.arch + ".rope."
    scaling = fields.get(rope_prefix + "scaling.type")
    if scaling and scaling.contents() not in ("none", "default"):
        raise ValueError(f"unsupported RoPE scaling {scaling.contents()!r}")
    for key in ("scaling.factor", "scale_linear", "freq_scale"):
        factor = fields.get(rope_prefix + key)
        if factor and float(factor.contents()) != 1.0:
            raise ValueError(f"unsupported {rope_prefix}{key}")
    if any(name.startswith(("rope_freqs.", "rope_factors_")) for name in weights.tensors):
        raise ValueError("precomputed RoPE frequency factors are unsupported")
    interval = meta("full_attention_interval")
    rotary_dims = list(meta("rope.dimension_sections"))
    if (head_dim, linear_dim, interval, meta("rope.dimension_count"), rotary_dims[:3]) != (
        256, 128, 4, 64, [11, 11, 10]
    ) or any(rotary_dims[3:]):
        raise ValueError("untested rotary or hybrid layer layout")
    config = Qwen3_5MoeTextConfig if moe else Qwen3_5TextConfig
    ffn = {"intermediate_size": meta("feed_forward_length")} if not moe else {
        "num_experts": expert_count,
        "num_experts_per_tok": meta("expert_used_count"),
        "moe_intermediate_size": meta("expert_feed_forward_length"),
        "shared_expert_intermediate_size": meta("expert_shared_feed_forward_length"),
    }
    cfg = config(
        vocab_size=int(weights.tensors["token_embd.weight"].shape[1]),
        hidden_size=hidden,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        rms_norm_eps=meta("attention.layer_norm_rms_epsilon"),
        max_position_embeddings=meta("context_length"),
        linear_conv_kernel_dim=meta("ssm.conv_kernel"),
        linear_key_head_dim=linear_dim,
        linear_value_head_dim=linear_dim,
        linear_num_key_heads=k_heads,
        linear_num_value_heads=v_heads,
        layer_types=["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(layers)],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": float(meta("rope.freq_base")),
            "partial_rotary_factor": meta("rope.dimension_count") / head_dim,
            "mrope_section": meta("rope.dimension_sections")[:3],
        },
        attention_dropout=0.0,
        attn_implementation="eager",
        **ffn,
    )
    cfg._experts_implementation = "eager"
    return cfg


def undo_value_head_order(tensor, axis, cfg, head_dim):
    """Undo the value-head transpose in llama.cpp's Qwen3.5 GGUF converter."""
    k_heads = cfg.linear_num_key_heads
    ratio = cfg.linear_num_value_heads // k_heads
    if ratio == 1:
        return tensor
    shape = tensor.shape
    grouped = (*shape[:axis], ratio, k_heads, head_dim, *shape[axis + 1:])
    return tensor.reshape(grouped).transpose(axis, axis + 1).contiguous().reshape(shape)


def hf_weight(name, value, cfg):
    hd = cfg.linear_value_head_dim
    if name in ("linear_attn.in_proj_qkv.weight", "linear_attn.conv1d.weight"):
        cut = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
        value = torch.cat((value[:cut], undo_value_head_order(value[cut:], 0, cfg, hd)))
        return value.unsqueeze(1) if name == "linear_attn.conv1d.weight" else value
    if name == "linear_attn.in_proj_z.weight":
        return undo_value_head_order(value, 0, cfg, hd)
    if name == "linear_attn.out_proj.weight":
        return undo_value_head_order(value, 1, cfg, hd)
    if name in ("linear_attn.dt_bias", "linear_attn.A_log",
                "linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight"):
        value = undo_value_head_order(value, 0, cfg, 1)
        return (-value).log() if name == "linear_attn.A_log" else value
    if name in ("input_layernorm.weight", "post_attention_layernorm.weight",
                "self_attn.q_norm.weight", "self_attn.k_norm.weight"):
        return value - 1  # Transformers adds one to these RMSNorm weights.
    if name == "mlp.shared_expert_gate.weight":
        return value.reshape(1, -1)
    return value


class SelectedExpertWeights:
    """Supply the indexed slices requested by Transformers' eager expert implementation."""

    def __init__(self, weights, prefix, gate_up):
        self.weights = weights
        self.prefix = prefix
        self.gate_up = gate_up

    def __getitem__(self, index):
        index = int(index)
        def load(projection):
            return self.weights.get(self.prefix + "ffn_" + projection + "_exps.weight", index, index + 1)[0]
        if self.gate_up:
            return torch.cat((load("gate"), load("up")))
        return load("down")


def load_block(weights, cfg, index):
    moe = weights.arch == "qwen35moe"
    with torch.device("meta"):
        layer = (Qwen3_5MoeDecoderLayer if moe else Qwen3_5DecoderLayer)(cfg, index)
    prefix = f"blk.{index}."
    if moe:
        for name in ("gate_up_proj", "down_proj"):
            delattr(layer.mlp.experts, name)
            accessor = SelectedExpertWeights(weights, prefix, name == "gate_up_proj")
            setattr(layer.mlp.experts, name, accessor)
    for name, empty in list(layer.named_parameters()):
        value = hf_weight(name, weights.get(prefix + WEIGHT_NAMES[name]), cfg)
        if value.shape != empty.shape:
            raise ValueError(f"{prefix}{name}: decoded {value.shape}, expected {empty.shape}")
        parent, key = name.rsplit(".", 1)
        setattr(layer.get_submodule(parent), key, nn.Parameter(value, requires_grad=False))
    return layer.eval()


@torch.inference_mode()
def score(weights, cfg, ids, prompt_length):
    moe = weights.arch == "qwen35moe"
    embeddings = {i: weights.get("token_embd.weight", i, i + 1)[0] for i in set(ids)}
    x = torch.stack([embeddings[i] for i in ids]).unsqueeze(0)
    del embeddings
    positions = torch.arange(len(ids)).unsqueeze(0)
    rotary = (Qwen3_5MoeTextRotaryEmbedding if moe else Qwen3_5TextRotaryEmbedding)(cfg)
    angles = rotary(x, positions.unsqueeze(0).expand(3, 1, -1))
    causal = torch.full((len(ids), len(ids)), -float("inf")).triu(1)[None, None, :, :]
    for i, block_type in enumerate(cfg.layer_types):
        layer = load_block(weights, cfg, i)
        x = layer(
            x, position_embeddings=angles, position_ids=positions,
            attention_mask=causal if block_type == "full_attention" else None,
            past_key_values=None,
        )
        del layer
    norm = (Qwen3_5MoeRMSNorm if moe else Qwen3_5RMSNorm)(cfg.hidden_size, eps=cfg.rms_norm_eps)
    norm.weight.copy_(weights.get("output_norm.weight") - 1)
    rows = norm(x[0, prompt_length - 1:])
    head = "output.weight" if "output.weight" in weights.tensors else "token_embd.weight"
    logits = torch.empty((len(rows), cfg.vocab_size), dtype=torch.float32)
    for first in range(0, cfg.vocab_size, 2048):
        stop = min(first + 2048, cfg.vocab_size)
        logits[:, first:stop] = F.linear(rows, weights.get(head, first, stop))
    if not logits.isfinite().all():
        raise ValueError("nonfinite reference logits")
    return logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ids", type=Path, required=True, help="JSON array, or object keyed by prompt length")
    parser.add_argument("--prompt-length", type=int, required=True, help="remaining IDs are teacher-forced")
    parser.add_argument("--output", type=Path, required=True, help="output NumPy .npy file")
    parser.add_argument("--ggml-library", type=Path, help="optional libggml-base CPU dequantization library")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.output.resolve() in (args.model.resolve(), args.ids.resolve()):
        parser.error("--output must be distinct from input files")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    ids = json.loads(args.ids.read_text())
    if isinstance(ids, dict):
        ids = ids[str(args.prompt_length)]
    with args.model.open("rb") as source:
        weights = Weights(args.model, source, args.ggml_library)
        cfg = configuration(weights)
        if not isinstance(ids, list) or not 1 <= args.prompt_length <= len(ids) <= cfg.max_position_embeddings:
            parser.error("invalid token list or prompt length")
        if any(type(i) is not int or not 0 <= i < cfg.vocab_size for i in ids):
            parser.error("token IDs must be integers within the vocabulary")
        logits = score(weights, cfg, ids, args.prompt_length)
    with args.output.open("wb") as target:
        np.save(target, logits.numpy(), allow_pickle=False)
    held = ids[args.prompt_length:]
    losses = F.cross_entropy(logits[:-1].double(), torch.tensor(held), reduction="none").tolist() if held else []
    print(json.dumps({"shape": list(logits.shape), "top_ids": logits.argmax(1).tolist(), "held_token_nll": losses}))


if __name__ == "__main__":
    main()
