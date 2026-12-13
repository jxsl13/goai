import io
import json
import threading
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from serve_compare import Sample, arrivals, chat, compare, engine_args, events, load_manifest, markdown, percentile, run_job, run_trace, summarize
from serve_workload import Job, Workloads


def event(data):
    return b"data: " + json.dumps(data).encode() + b"\n\n"


class ServeCompareTest(unittest.TestCase):
    def test_arrivals_are_repeatable_and_open_loop(self):
        first = arrivals(2, 8, 1867)
        self.assertEqual(first, arrivals(2, 8, 1867))
        self.assertNotEqual(first, arrivals(2, 8, 1868))
        self.assertEqual(first[0], 0)
        self.assertTrue(all(b > a for a, b in zip(first, first[1:])))

    def test_manifest_accepts_llama_name_but_rejects_path_components(self):
        manifest = [{"name": "llama.cpp", "model": "qwen35", "command": ["server"],
                     "version": "b13171", "checkpoint": "q4"}]
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "engines.json"
            path.write_text(json.dumps(manifest))
            self.assertEqual(load_manifest(path), manifest)
            manifest[0]["name"] = "../llama"
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                load_manifest(path)

    def test_trace_caps_workers_without_changing_arrivals(self):
        barrier = threading.Barrier(2, timeout=2)

        def job(*args):
            barrier.wait()
            return [Sample(completion_tokens=1)]

        with patch("serve_compare.run_job", side_effect=job):
            samples, elapsed, peak = run_trace("http://mock/v1", {}, [None]*4, [0.0]*4, 2, 5)
        self.assertEqual(len(samples), 4)
        self.assertGreater(elapsed, 0)
        self.assertEqual(peak, 2)

    def test_shared_pool_ceiling_preserves_slot_context(self):
        engine = {"command": ["server", "--ctx-size", "{context_total}",
                              "--kv-unified-per-slot", "{context}", "--parallel", "{concurrency}"]}
        self.assertEqual(engine_args(engine, "127.0.0.1", 8000, 64, 9216)[2], "589824")
        engine["context_pool_limit"] = 196608
        self.assertEqual(engine_args(engine, "127.0.0.1", 8000, 64, 9216)[2:],
                         ["196608", "--kv-unified-per-slot", "9216", "--parallel", "64"])
        self.assertEqual(engine_args(engine, "127.0.0.1", 8000, 16, 9216)[2], "147456")

    def test_manifest_rejects_malformed_or_unused_pool_ceiling(self):
        engine = {"name": "llama.cpp", "model": "qwen35", "command": ["server", "{context_total}"],
                  "version": "b13171", "checkpoint": "q4"}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "engines.json"
            for value in (True, 0, -1, 196608.0, "196608"):
                path.write_text(json.dumps([engine | {"context_pool_limit": value}]))
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    load_manifest(path)
            path.write_text(json.dumps([engine | {"context_pool_limit": 196608, "command": ["server"]}]))
            with self.assertRaisesRegex(ValueError, "requires.*context_total"):
                load_manifest(path)

    def test_launch_failure_keeps_the_planned_pool_in_report(self):
        engine = {"name": "llama.cpp", "model": "qwen35", "command": ["server", "{context_total}"],
                  "version": "b13171", "checkpoint": "q4", "context_pool_limit": 196608}
        workloads = SimpleNamespace(jobs=lambda *_: [Job([], [1])])
        with tempfile.TemporaryDirectory() as root, patch("serve_compare.launch", side_effect=RuntimeError("not ready")):
            args = SimpleNamespace(output=Path(root) / "report.json", tokenizer=Path(root),
                                   transformers_version="fixture", seed=1867, rate=1, requests=1,
                                   context=9216, agent_prefix=4096, workloads=["short"], concurrency=[64],
                                   repeats=1, timeout=1, resume=False)
            report = compare(args, [engine], workloads)
            self.assertEqual(report["runs"][0]["context_total"], 196608)
            self.assertEqual(report["runs"][0]["error"], "not ready")
            self.assertIn("196,608 tokens", markdown(report))
            with self.assertRaisesRegex(ValueError, "must fit one request"):
                compare(args, [engine | {"context_pool_limit": 8192}], workloads)

    def test_resume_restarts_only_the_interrupted_arm_and_checks_configuration(self):
        engines = [{"name": name, "model": "qwen35", "command": ["server"],
                    "version": "fixture", "checkpoint": "q4"} for name in ("one", "two")]
        workloads = SimpleNamespace(jobs=lambda *_: [Job([{"role": "user", "content": "hello"}], [1])])
        with tempfile.TemporaryDirectory() as root:
            args = SimpleNamespace(output=Path(root) / "report.json", tokenizer=Path(root),
                                   transformers_version="fixture", seed=1867, rate=1, requests=1,
                                   context=1024, agent_prefix=4096, workloads=["short"], concurrency=[1],
                                   repeats=2, timeout=1, resume=False)
            with patch("serve_compare.launch", side_effect=[RuntimeError("recorded failure"), KeyboardInterrupt]):
                with self.assertRaises(KeyboardInterrupt):
                    compare(args, engines, workloads)

            before = json.loads(args.output.read_text())
            self.assertEqual(len(before["runs"]), 1)
            args.resume = True
            with patch("serve_compare.launch", side_effect=RuntimeError("next failure")) as launch:
                after = compare(args, engines, workloads)
            self.assertEqual([call.args[0]["name"] for call in launch.call_args_list], ["two", "two", "one"])
            self.assertEqual(after["runs"][0], before["runs"][0])
            self.assertIn("multiple sessions", markdown(after))
            with patch("serve_compare.launch") as launch:
                self.assertEqual(compare(args, engines, workloads), after)
                launch.assert_not_called()
            args.timeout = 5
            with self.assertRaisesRegex(ValueError, "resume requires"):
                compare(args, engines, workloads)
            args.timeout = 1
            changed = SimpleNamespace(jobs=lambda *_: [Job([{"role": "user", "content": "changed"}], [1])])
            with self.assertRaisesRegex(ValueError, "resume requires"):
                compare(args, engines, changed)

    def test_initial_interruption_leaves_a_resumable_report(self):
        engine = {"name": "local", "model": "qwen35", "command": ["server"],
                  "version": "fixture", "checkpoint": "q4"}
        workloads = SimpleNamespace(jobs=lambda *_: [Job([], [1])])
        with tempfile.TemporaryDirectory() as root:
            args = SimpleNamespace(output=Path(root) / "report.json", tokenizer=Path(root),
                                   transformers_version="fixture", seed=1867, rate=1, requests=1,
                                   context=1024, agent_prefix=4096, workloads=["short"], concurrency=[1],
                                   repeats=1, timeout=1, resume=False)
            with patch("serve_compare.launch", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    compare(args, [engine], workloads)
            self.assertEqual(json.loads(args.output.read_text())["runs"], [])
            args.resume = True
            with patch("serve_compare.launch", side_effect=RuntimeError("recorded failure")) as launch:
                compare(args, [engine], workloads)
            launch.assert_called_once()

    def test_mixed_samplers_send_per_job_options(self):
        workload = Workloads.__new__(Workloads)
        workload.sized = lambda _, question: [{"role": "user", "content": question}]
        jobs = workload.jobs("mixed-samplers", 6)
        self.assertEqual([job.structured for job in jobs], [True, False, False, True, False, False])
        self.assertEqual([job.options.get("seed") for job in jobs], [None, None, 1866, None, None, 1869])

        payloads = []
        def capture(req, timeout):
            payloads.append(json.loads(req.data))
            return io.BytesIO(b"data: [DONE]\n\n")

        with patch("serve_compare.urlopen", side_effect=capture):
            engine = {"model": "qwen35", "request_options": {"top_p": 1, "speculative": False}}
            for job in jobs[:3]:
                run_job("http://mock/v1", engine, job, 5, 0)
        self.assertEqual([x["temperature"] for x in payloads], [0, 0, 0.8])
        self.assertEqual([x["top_p"] for x in payloads], [1, 1, 0.9])
        self.assertEqual(payloads[2]["seed"], 1866)
        self.assertEqual(payloads[0]["response_format"], {"type": "json_object"})

    def test_sse_multiple_data_lines_and_comments(self):
        body = io.BytesIO(b": ping\r\n\r\ndata: {\r\ndata: }\r\n\r\ndata: [DONE]\n")
        self.assertEqual(list(events(body)), [b"{\n}", b"[DONE]"])

    def test_metrics_distinguish_events_and_tokens(self):
        body = b"".join([
            event({"choices": [{"delta": {"role": "assistant"}}]}),
            event({"choices": [{"delta": {"content": "first pair"}}]}),
            event({"choices": [{"delta": {"content": " then more words"}}]}),
            event({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
            event({"choices": [], "usage": {"prompt_tokens": 128, "completion_tokens": 5}}),
            b"data: [DONE]\n\n",
        ])
        clock = iter([1.25, 1.5, 1.7, 1.75]).__next__
        with patch("serve_compare.urlopen", return_value=io.BytesIO(body)):
            result, text = chat("http://mock/v1", "model", [], 10, False, {}, 5, 1, clock)
        self.assertEqual(text, "first pair then more words")
        self.assertEqual(result.chunks, 2)
        self.assertEqual(result.queue, 0.25)
        self.assertEqual(result.ttft, 0.5)
        self.assertAlmostEqual(result.event_gaps[0], 0.2)
        self.assertAlmostEqual(result.tpot, 0.05)
        self.assertEqual(result.completion_tokens, 5)
        self.assertFalse(result.error)

    def test_errors_are_not_successful_throughput(self):
        samples = [Sample(completion_tokens=10, ttft=.4, e2e=1), Sample(completion_tokens=6, error="truncated")]
        got = summarize(samples, 2)
        self.assertEqual(got["succeeded"], 1)
        self.assertEqual(got["failed"], 1)
        self.assertEqual(got["output_tok_s"], 5)
        self.assertEqual(got["ttft_p99_ms"], 400)
        self.assertEqual(got["errors"], ["truncated"])

    def test_structured_workload_checks_output(self):
        body = b"".join([
            event({"choices": [{"delta": {"content": "plain text"}, "finish_reason": "stop"}]}),
            event({"usage": {"prompt_tokens": 128, "completion_tokens": 2}}),
            b"data: [DONE]\n\n",
        ])
        with patch("serve_compare.urlopen", return_value=io.BytesIO(body)):
            sample, _ = chat("http://mock/v1", "model", [], 10, True, {}, 5, 1)
        self.assertTrue(sample.error)

    def test_report_lists_launch_and_request_failure(self):
        report = {"machine": "M2 Pro", "arrival_rate_jobs_s": 2, "seed": 1867, "jobs": 8,
                  "context": 8192, "timing": "timing", "memory": "memory",
                  "engines": [{"name": "local", "version": "1", "checkpoint": "q4"}],
                  "runs": [{"engine": "local", "workload": "short", "concurrency": 4,
                            "log": "launch.log", "error": "failed to launch"},
                           {"engine": "local", "workload": "structured", "concurrency": 1,
                            "summary": summarize([Sample(error="HTTP 400")], 1)}]}
        text = markdown(report)
        self.assertIn("failed to launch", text)
        self.assertIn("HTTP 400", text)
        self.assertIn("0/1", text)
        self.assertEqual(percentile([], 99), None)


if __name__ == "__main__":
    unittest.main()
