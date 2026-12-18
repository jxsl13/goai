import io
import json
from pathlib import Path
import tempfile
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
        report = dict(versions=["goai", "build 123"], output=128, host={"cpu": "test"},
                      models=[dict(model="test", cases=[dict(length=600, streams=4)], runs=runs)])
        # Mean of the two ratios is 1.25, ratio of the two means is 0.8.
        self.assertIn("| test | 600 | 4 | 1.250× | 1.250× | 1.250× |", matrix.table(report))
        runs[3]["probes"].clear()
        with self.assertRaisesRegex(ValueError, "incomplete paired probes"):
            matrix.table(report)
        runs.pop()
        with self.assertRaises(ValueError):
            matrix.table(report)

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
