# Hybrid CLS-v2 on M2 Pro

For [#2547](https://github.com/jxsl13/goai/issues/2547), keep compression
**opt-in for long, frequently reused prefixes**. On a 16K prose prefix,
median warm latency fell from 114 to 63 ms. Preparing the register cost
17.8 seconds. Dense lookup lost an answer even without an overflow
signal. Prefer full KV for one-off questions, exhaustive extraction or
tasks requiring faithful recall.

## Use a prepared register

[Hybrid CLS-v2](https://github.com/Symbolia-Assurance/hybrid-cls-v2/tree/5b0226e61686230b49dd5c637577e169945c7f63/hybrid_cls_v2)
selects spans and adapts attention projections during prefill. The
[exporter](../scripts/export_hybrid_cls.py) takes the result of the
upstream Python prefill. GoAI runs inference and materializes its own
paged KV on Metal. There is no Python dependency in the Go server.

Use a trusted local register from the same dense Qwen3 weights and
tokenizer as the serving GGUF. Shape checks cannot establish model
identity. The exporter supports the standard Hugging Face Q, K, V
and output projection names. It refuses empty prefixes, unsupported
targets, invalid factors, reported spill and known symbol evictions.
Use the full original context on the base model in those cases. A
static export cannot run the upstream query-specific spill router.

Use the upstream package in a separate Python environment. The measured
versions were PyTorch 2.12.1, Transformers 5.14.1, NumPy 2.5.1 and
`gguf` 0.19.0. Put the parent of the upstream `hybrid_cls_v2` package
on `PYTHONPATH`. Check the [upstream package license](https://github.com/Symbolia-Assurance/hybrid-cls-v2/blob/5b0226e61686230b49dd5c637577e169945c7f63/hybrid_cls_v2/LICENSE-MITNC-1.0).
No upstream implementation or learned weights are bundled.

With an existing upstream model and tokenizer, create a register from
trusted text in that environment. Keep the register, adapter and prefix
private. Use a separate key file and namespace per deployment.

```python
from pathlib import Path
from hybrid_cls_v2 import CLSV2Config, CLSV2Engine

key = Path("session.key").read_bytes()
text = Path("notes.txt").read_text(encoding="utf-8")
batch = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False,
                  return_tensors="pt")
engine = CLSV2Engine(CLSV2Config(isolation_hmac_key=key))
register = engine.prefill(model.eval(), batch.input_ids.to(model.device),
                          source_text=text, repo_id="notes",
                          offset_mapping=batch.offset_mapping[0].tolist())
Path("notes.register").write_bytes(register.serialize())
```

Export to a new directory. The adapter already includes the upstream
scale. Load it as a named module at unit scale. Use a fresh name and
directory after updating a register.

```sh
python3 scripts/export_hybrid_cls.py notes.register "$MODEL" notes-session \
  --repo-id notes --key-file session.key
go run ./cmd/gollama -m "$MODEL" --alias base --strict-model-name \
  --lora-modules notes=notes-session/adapter.gguf --cache-prompt \
  --kv-type q8q4 -np 1 -c 4096 --calibrate off --spec-type none
```

Send the prefix and a new suffix on each request. Preserve the exact IDs
so the server can reuse cached pages. Include any model-specific prompt
format in the prepared prefix and suffix. Use a context size large enough
for prefix, query and generated tokens together.

```python
import json
from pathlib import Path
from urllib.request import Request, urlopen

prefix = json.loads(Path("notes-session/prefix.json").read_text())
for question in ["The official color for project Amber is", "The official color for project Birch is"]:
    body = dict(model="notes", prompt=prefix + ["\n" + question],
                temperature=0, n_predict=1, cache_prompt=True)
    req = Request("http://127.0.0.1:9931/completion", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req) as response:
        reply = json.load(response)
    print(reply["timings"]["cache_n"], reply["content"])
```

## Measurements

GoAI 3a438d769, Go 1.27.5, 32 GiB M2 Pro, Qwen3-0.6B-Q8_0.gguf
(SHA-256 `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`).
For the upstream prefill we dequantized that same GGUF into a local
FP32 Qwen3 model on MPS. GoAI supplied BPE IDs and offsets. The default
compressor used 256-token chunks, a 1536-token maximum and 112 learned
rank-32 attention factor pairs. All 224 factor tensors in each exported
GGUF and the retained IDs matched the upstream unpacker exactly.

Spread eight distinct project colors across each prefix. Use repeated
progress reports as prose filler and numbered function definitions as
code filler. In the dense case also fill the gaps with similar numbered
project records and ask about eight of those records. Test first-token
color recall on the same IDs for each method. Use one slot, Q8 keys,
Q4 values, prompt reuse on, speculation and calibration off, and capacity
of prefix length plus 256 tokens. Alternate two launch pairs per input
in reverse order. Send the eight questions twice per launch with greedy
sampling, EOS ignored and eight outputs. Warm time is the mean of the
two per-launch medians after excluding each launch's first request.

| Input | Retained IDs | Preparation s | First HTTP s, full / CLS | Warm ms, full / CLS | Recall, full / CLS |
|---|---:|---:|---:|---:|---:|
| 8192 prose | 826 | 9.85 | 4.74 / 0.32 | 82.59 / 64.83 | 8 / 8 |
| 8192 code | 1033 | 15.63 | 4.74 / 0.39 | 89.33 / 64.51 | 8 / 8 |
| 16384 prose | 826 | 17.79 | 14.90 / 0.32 | 113.90 / 63.43 | 8 / 8 |
| 8192 dense | 841 | 21.90 | 4.75 / 0.32 | 91.85 / 64.27 | 3 / 2 |

Preparation is one synchronized upstream prefill per input, excluding
model loading, export and server startup. At the observed rates,
recovering that cost takes about 307 total queries for 8K prose, 456 for
8K code and 65 for 16K prose. These extrapolations assume the prefix
remains cached. The 16K result comes from a particularly repetitive
input. Only four chunks triggered training there, compared with 32 on
dense text. Cold costs depend on content.

The packed upstream register was 8.76 MiB. GoAI loads a 35 MiB FP32
adapter payload, with about 63 MiB of planned Metal adapter stacks
including grouped QKV. At 8192 tokens the logical KV pages took 378 MiB
with Q8/Q4 or 896 MiB with F16. With the retained prefix alone the
Q8/Q4 pages took 38.39 MiB for prose and 48.73 MiB for code. Page totals
exclude weights, adapter storage, unused capacity, scratch and the
original text required for fallback.

In a separate direct GoAI Metal test with a reusable prefix, four
alternating runs of F16 KV reduced warm eight-token median time from
118.52 to 73.31 ms for 8K prose and 117.30 to 68.81 ms for 8K code.
A one-run Q8/Q4 control using just the selected spans also got 8/8 on
each easy task and ran faster than the learned adapter. Equal-length
tails got 1/8 and 2/8. These tasks demonstrate span selection value but
do not establish a quality benefit from the learned weights.

The upstream session used the Hugging Face cache fallback. Its top
token agreed with GoAI Q8/Q4 at 39 of 40 distinct queries across the
four contexts, including both named and numbered questions on the dense
context. The mismatch was a numbered record. The compressor marked
every register within capacity. That signal alone cannot ensure recall.
