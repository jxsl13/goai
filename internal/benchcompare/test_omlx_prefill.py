import io
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import omlx_prefill as compare


class NativePrefillTest(unittest.TestCase):
    def test_checkpoint_and_context_per_engine(self):
        args = SimpleNamespace(goai="gollama", llama="llama-server", mlx_model="mlx", gguf="q.gguf")
        for engine, expected in (("goai", "q.gguf"), ("goai-mlx", "mlx"), ("llama.cpp", "q.gguf")):
            cmd = compare.server_command(args, engine, 1)
            self.assertEqual(cmd[cmd.index("-m") + 1], expected)
            self.assertEqual(cmd[cmd.index("-c") + 1], "{context_total}")
            self.assertEqual("--kv-unified-per-slot" in cmd, engine != "llama.cpp")
        self.assertIn("--kv-unified-per-slot", compare.server_command(args, "llama.cpp", 4))

    def test_memory_guard_is_opt_in(self):
        args = SimpleNamespace(omlx="omlx", mlx_model=Path("models/model"),
                               dir=Path("trial"), omlx_memory_guard_gb=None)
        self.assertNotIn("--memory-guard-gb", compare.native_command(args, "0"))
        args.omlx_memory_guard_gb = 23
        cmd = compare.native_command(args, "1")
        self.assertEqual(cmd[cmd.index("--memory-guard-gb") + 1], "23")
        self.assertEqual(cmd[cmd.index("--base-path") + 1], str(Path("trial/state-1")))

    def test_native_tokens_must_match_gguf_in_order(self):
        with patch.object(compare, "post", return_value=io.BytesIO(b'{"tokens":[3,2]}')):
            with self.assertRaisesRegex(ValueError, "tokenizers disagree"):
                compare.verified_input("http://server/v1", "hi", [2, 3], "native", 10)

    def test_same_ids_and_distinct_wire_formats(self):
        row = ("sample text", [1, 23])
        hashes = []
        for native_model in (None, "native"):
            sample = {"usage": {"prompt_tokens_details": {"cached_tokens": 0}}}
            with patch.object(compare, "measure_completion", return_value=sample) as send:
                result = compare.send_completion("server", row, 12, 10, native_model=native_model)
                _, body, count, _, headers = send.call_args.args
                self.assertEqual(count, 2)
                self.assertEqual(body["prompt"], row[0] if native_model else row[1])
                if native_model:
                    self.assertEqual(headers["X-oMLX-Cache"], "off")
                else:
                    self.assertFalse(body["cache_prompt"])
                hashes.append(result["input_sha256"])
        self.assertEqual(*hashes)

    def test_missing_cache_count_is_inconclusive(self):
        with patch.object(compare, "measure_completion", return_value={"usage": {}}):
            with self.assertRaisesRegex(ValueError, "zero cached-token"):
                compare.send_completion("server", ("x", [2]), 4, 10, native_model="native")
