import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import frontier_matrix as matrix


def stream(prompt=3, output=4, cached=0, chunks=4):
    frames = [{"choices": [{"text": str(i)}]} for i in range(chunks)]
    frames.append({"usage": {"prompt_tokens": prompt, "completion_tokens": output,
                             "prompt_tokens_details": {"cached_tokens": cached}}})
    return io.BytesIO(b"".join(b"data: " + json.dumps(frame).encode() + b"\n\n"
                               for frame in frames) + b"data: [DONE]\n\n")


class MatrixTest(unittest.TestCase):
    def test_completion(self):
        with patch.object(matrix, "post", return_value=stream()) as post, \
                patch.object(matrix.time, "monotonic", side_effect=[10, 12, 13, 14, 16]):
            sample = matrix.completion("server/v1", [1, 2, 3], 4, 10)
        self.assertEqual(sample["times"], [2, 3, 4, 6])
        self.assertEqual(sample["prefill"], 1.5)
        self.assertEqual(sample["decode"], 0.75)
        url, body, timeout = post.call_args.args
        self.assertEqual((url, timeout), ("server/v1/completions", 10))
        self.assertEqual(body["prompt"], [1, 2, 3])
        self.assertFalse(body["cache_prompt"])
        self.assertTrue(body["ignore_eos"])

    def test_unusable_streams(self):
        for kwargs in (dict(prompt=2), dict(output=3), dict(cached=1), dict(chunks=1)):
            with self.subTest(**kwargs), patch.object(matrix, "post", return_value=stream(**kwargs)):
                with self.assertRaises(ValueError):
                    matrix.completion("server", [1, 2, 3], 4, 10)

    def test_fingerprints_are_compared_by_request(self):
        probes = [dict(requests=[dict(text_sha256=x) for x in row])
                  for row in ("ab", "ab", "ba", "aa")]
        self.assertEqual(matrix.matches(probes, 2), ["1/2", "0/2", "3/4"])
        with self.assertRaises(ValueError):
            matrix.matches(probes, 3)

    def test_pairing(self):
        requests = [{"text_sha256": "a"}] * 4
        runs = [dict(engine=name, probes=[dict(prefill=x, decode=x, aggregate=x, requests=requests)])
                for name, x in zip(matrix.ORDER, [2, 1, 4, 2])]
        for run in runs:
            run["limits"] = {"batch": 512, "prefill": 512}
        report = dict(versions=["goai", "build 123"], output=128, host={"cpu": "test"},
                      models=[dict(model="test", cases=[dict(length=600, streams=4)], runs=runs)])
        # Mean of the two ratios is 1.25, ratio of the two means is 0.8.
        self.assertIn("| test | 600 | 4 | 1.250× | 1.250× | 1.250× |", matrix.table(report))
        runs[0]["limits"]["prefill"] = 32
        mixed = matrix.table(report)
        self.assertIn("2.000× / 0.500×", mixed)
        self.assertIn("| 32 / 512 |", mixed)
        self.assertNotIn("1.250×", mixed)
        for run in runs:
            del run["limits"]
        self.assertIn("| ? / ? |", matrix.table(report))
        runs[3]["probes"].clear()
        with self.assertRaisesRegex(ValueError, "incomplete paired probes"):
            matrix.table(report)
        runs.pop()
        with self.assertRaises(ValueError):
            matrix.table(report)

    def test_reported_limits(self):
        plan = {"goai_plan": {"token_budget": 512, "prefill_chunk": 32}}
        with patch.object(matrix, "urlopen", return_value=io.BytesIO(json.dumps(plan).encode())) as get:
            self.assertEqual(matrix.prefill_limits("goai", "http://host/v1", None, 10),
                             {"batch": 512, "prefill": 32})
            get.assert_called_once_with("http://host/props", timeout=10)
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "peer.log"
            log.write_text("0.04 I llama_context: n_batch    = 512\n0.04 I llama_context: n_ubatch = 96\n")
            self.assertEqual(matrix.prefill_limits("llama.cpp", "", log, 10),
                             {"batch": 512, "prefill": 96})
            log.write_text("unreported limits")
            self.assertEqual(matrix.prefill_limits("llama.cpp", "", log, 10),
                             {"batch": None, "prefill": None})

    def test_explicit_prefill_rows(self):
        for peer in (False, True):
            args = matrix.command("server", "model", peer, 96)
            self.assertEqual(args[args.index("-b") + 1], "96")
            self.assertEqual(args[args.index("-ub") + 1], "96")
            self.assertNotIn("-ub", matrix.command("server", "model", peer))

    def test_width_mismatch_retains_evidence_before_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(goai="goai", llama="llama", dir=Path(tmp), timeout=1, prefill_rows=512)
            entry = {"runs": [], "cases": []}
            report = {"models": [entry]}
            with patch.object(matrix, "quiet_gpu"), patch.object(matrix, "launch") as launch, \
                    patch.object(matrix, "prefill_limits", return_value={"batch": 512, "prefill": 32}), \
                    patch.object(matrix, "completion") as completion:
                launch.return_value.__enter__.return_value = ("http://host/v1", None, ["goai"])
                with self.assertRaisesRegex(ValueError, "requested 512 rows"):
                    matrix.paired(args, report, "model", entry, 1, 8192, [1], 0)
                completion.assert_not_called()
            saved = json.loads((args.dir / "results.json").read_text())["models"][0]["runs"][0]
            self.assertEqual(saved["limits"]["prefill"], 32)
            self.assertEqual(saved["probes"], [])

    def test_first_response_includes_launch_and_readiness(self):
        args = SimpleNamespace(goai="a", llama="b", prefill_rows=None, dir=Path("."), timeout=5)
        entry = {"cases": [], "runs": []}
        first = {"times": [0.25, 0.5], "text_sha256": "abc"}
        with patch.object(matrix, "ORDER", ("goai",)), patch.object(matrix, "quiet_gpu"), \
                patch.object(matrix, "launch") as launch, patch.object(matrix, "prefill_limits"), \
                patch.object(matrix, "completion", return_value=first) as completion, \
                patch.object(matrix.time, "monotonic", side_effect=[10, 12, 12.5]):
            launch.return_value.__enter__.return_value = ("http://host/v1", None, ["a"])
            matrix.paired(args, {}, "model", entry, 1, 8192, [1, 2], 0)
        completion.assert_called_once_with("http://host/v1", [1, 2], 8, 5)
        self.assertEqual(entry["runs"][0]["startup"], {
            "ready_s": 2, "first_request": first, "first_text_s": 2.75})
        self.assertEqual(entry["runs"][0]["probes"], [])

    def test_pin_checked_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results"
            argv = ["matrix", "--goai", __file__, "--llama", __file__, "--build", "b123",
                    "--dir", str(out), "model.gguf"]
            with patch("sys.argv", argv), patch("sys.stderr", io.StringIO()), \
                    patch.object(matrix.subprocess, "check_output", side_effect=["goai", "build 1234"]), \
                    self.assertRaises(SystemExit):
                matrix.main()
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
