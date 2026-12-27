"""Tests for the optional Hybrid CLS-v2 to gollama exporter."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import export_hybrid_cls as bridge


def register(tokens, *, spill=False, evictions=0):
    return SimpleNamespace(
        hippocampus_token_ids=lambda: SimpleNamespace(tolist=lambda: tokens),
        spill_summary=lambda: SimpleNamespace(
            should_escalate_to_ol=spill, evicted_symbol_count=evictions
        ),
    )


class ExportTest(unittest.TestCase):
    def test_prefix(self):
        self.assertEqual(bridge.retained_tokens(register([0, 7, 0]), 8), [0, 7, 0])
        for bad in ([], [-1], [8], [0.5], [True]):
            with self.assertRaises(ValueError):
                bridge.retained_tokens(register(bad), 8)
        for args in ({"spill": True}, {"evictions": 1}):
            with self.assertRaisesRegex(ValueError, "spill"):
                bridge.retained_tokens(register([1], **args), 8)

    def test_target_names(self):
        for leaf, suffix in (("q", "q"), ("k", "k"), ("v", "v"), ("o", "output")):
            name = bridge.projection_name(f"model.layers.13.self_attn.{leaf}_proj")
            self.assertEqual(name, f"blk.13.attn_{suffix}.weight")
        for bad in ("q_proj", "model.layers.1.mlp.down_proj", "model.layers.-1.self_attn.k_proj"):
            with self.assertRaises(ValueError):
                bridge.projection_name(bad)

    def test_gguf(self):
        try:
            import gguf
            import numpy as np
            import torch
        except ImportError as exc:
            self.skipTest(str(exc))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            writer = gguf.GGUFWriter(path / "base.gguf", "qwen3")
            writer.add_tensor("token_embd.weight", np.zeros((8, 4), dtype=np.float32))
            writer.add_tensor("blk.0.attn_q.weight", np.zeros((6, 4), dtype=np.float32))
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()

            a = torch.arange(8, dtype=torch.float32).reshape(2, 4)
            b = torch.arange(12, dtype=torch.float32).reshape(6, 2)
            reg = register([3, 5])
            factors = {"model.layers.0.self_attn.q_proj": (a, b)}
            reg.neocortex = SimpleNamespace(unpack=lambda **kw: factors)
            out = path / "session"
            bridge.export(reg, path / "base.gguf", out)
            self.assertEqual(json.loads((out / "prefix.json").read_text()), [3, 5])
            reader = gguf.GGUFReader(out / "adapter.gguf")
            self.assertEqual(reader.fields["adapter.type"].contents(), "lora")
            self.assertNotIn("adapter.lora.alpha", reader.fields)
            tensors = {t.name: t.data for t in reader.tensors}
            np.testing.assert_array_equal(tensors["blk.0.attn_q.weight.lora_a"], a.numpy())
            np.testing.assert_array_equal(tensors["blk.0.attn_q.weight.lora_b"], b.numpy())
            with self.assertRaises(FileExistsError):
                bridge.export(reg, path / "base.gguf", out)
            for pair in ((a, b.T), (a, b * float("nan"))):
                factors["model.layers.0.self_attn.q_proj"] = pair
                with self.assertRaises(ValueError):
                    bridge.export(reg, path / "base.gguf", path / "invalid")
                self.assertFalse((path / "invalid").exists())


if __name__ == "__main__":
    unittest.main()
