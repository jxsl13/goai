# Cold and warm greedy structured generation on M2 Pro

A single greedy Metal request tries the 32 highest-scoring tokens in their
existing score and token-ID tie order. The first grammar-valid candidate
is the exact masked argmax. A miss takes the complete vocabulary-mask
path. The native regression compares the chosen token, EOS and continuation
state with that path, including ties, hard biases and nonfinite scores.

| Median HTTP latency (ms) | First content, original → candidate | Complete reply, original → candidate |
| --- | ---: | ---: |
| JSON object, first request | 111.5 → 34.8 | 290.7 → 152.7 |
| JSON object, repeated request | 19.4 → 18.4 | 132.9 → 126.5 |
| Weather schema, first request | 108.1 → 31.8 | 295.4 → 159.6 |
| Weather schema, repeated request | 19.1 → 18.7 | 186.7 → 147.8 |

The system had an Apple M2 Pro with 19 GPU cores and 32 GB of unified
memory. The model was Qwen3.5-0.8B-MTP-Q4_K_M.gguf, SHA-256
`ac7c9d7a1b3e3695bb3bd50f8ceaa97f9c93e99ccc3d3d1a620301b6dd6d3d86`.
Speculation and thinking were disabled. Each fresh process warmed its
model with an ordinary chat completion, then completed six structured
requests of one kind at temperature zero. The first request had a cold
grammar. The next five reused the process with prompt caching disabled.
The benchmark times the first nonempty SSE content chunk and the complete
response. All 72 responses parsed as JSON. Greedy text matched byte for
byte within each workload. The timing sample counts per build and workload
are three cold and fifteen warm requests.

The [raw samples](samples.jsonl) label `55f2b6035` as `newbase` and the
candidate as `device`. To reproduce, build the benchmark's baseline and
candidate versions of `./cmd/gollama` into separate executables. From this
directory run the following command using absolute executable paths.

```sh
python3 measure.py /path/to/Qwen3.5-0.8B-MTP-Q4_K_M.gguf /path/to/baseline /path/to/candidate > samples-new.jsonl
```

[Measurement driver and exact prompts](measure.py)
