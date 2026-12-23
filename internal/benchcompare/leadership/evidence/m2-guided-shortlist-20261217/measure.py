"""Measure first content and completion time for cold and warm grammar states."""

import argparse
import contextlib
import json
import socket
import subprocess
import time
import urllib.error
import urllib.request


WEATHER = {
    "type": "json_schema",
    "json_schema": {
        "name": "weather",
        "schema": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "temperature": {"type": "number"},
                "weather": {"type": "string"},
            },
            "required": ["city", "temperature", "weather"],
            "additionalProperties": False,
        },
    },
}
CASES = [
    ("object", {"type": "json_object"},
     "List the capital city and country for Germany as a JSON object with city and country string fields."),
    ("weather", WEATHER, "Extract city, weather and temperature as JSON. Berlin is cloudy at 7 degrees Celsius."),
]
CLIENT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@contextlib.contextmanager
def serve(binary, model):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    args = [binary, "-m", model, "--host", "127.0.0.1", "--port", str(port),
            "--parallel", "1", "--calibrate", "off", "--speculative", "off",
            "--ctx-size", "1024", "--ubatch-size", "128", "--ignore-eos",
            "--reasoning", "off"]
    with subprocess.Popen(args, stdout=subprocess.DEVNULL) as proc:
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited with {proc.returncode}")
                try:
                    with CLIENT.open(url + "/health", timeout=1) as response:
                        if json.load(response)["status"] == "ok":
                            break
                except urllib.error.URLError:
                    pass
                time.sleep(0.1)
            else:
                raise TimeoutError("server failed to become ready")
            yield url + "/v1/chat/completions"
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return CLIENT.open(req, timeout=60)


def measure(url, prompt, response_format):
    body = {"messages": [{"role": "user", "content": prompt}], "cache_prompt": False,
            "response_format": response_format, "temperature": 0, "ignore_eos": False,
            "stream": True, "max_tokens": 64}
    chunks = []
    first = None
    start = time.perf_counter()
    with post(url, body) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            choices = json.loads(line[6:])["choices"]
            if choices and (piece := choices[0]["delta"].get("content")):
                if first is None:
                    first = time.perf_counter() - start
                chunks.append(piece)
    elapsed = time.perf_counter() - start
    text = "".join(chunks)
    json.loads(text)
    return {"ttft": first, "s": elapsed, "text": text}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    args = parser.parse_args()
    outputs = {}
    for build in ("baseline", "candidate", "candidate", "baseline", "baseline", "candidate"):
        for name, response_format, prompt in CASES:
            with serve(getattr(args, build), args.model) as url:
                with post(url, {"messages": [{"role": "user", "content": "hello"}],
                                "temperature": 0, "max_tokens": 2}) as warmup:
                    json.load(warmup)
                for run in range(6):
                    record = measure(url, prompt, response_format)
                    if record["text"] != outputs.setdefault(name, record["text"]):
                        raise RuntimeError(f"greedy output differed for {name}")
                    print(json.dumps({"build": build, "name": name, "run": run, **record}), flush=True)


if __name__ == "__main__":
    main()
