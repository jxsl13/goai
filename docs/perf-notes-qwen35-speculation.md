# Qwen3.5-9B speculation on M2 Pro

The comparison used macOS 27.0.1, a 32 GiB M2 Pro, Go 1.27.5,
GoAI revision `3c1ff087c`, and llama.cpp b13171 (`88405c1af`).
Each engine served the same five tokenized prompts greedily at concurrency
one, in two opposite engine orders. All 50 requests returned 128 tokens.
All engines used the same target checkpoint at a context limit of 4,096.
The GoAI arms used contiguous KV. The llama.cpp arms used F16 K and V
with flash attention enabled.

| Engine and mode | Code tok/s | Debug tok/s | Prose tok/s | Structured tok/s | Translation tok/s | Paired median versus GoAI MTP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GoAI without speculation | 31.61 | 31.54 | 31.38 | 31.46 | 31.39 | 1.16× |
| GoAI MTP | 27.64 | 25.19 | 27.06 | 29.64 | 26.28 | 1.00× |
| llama.cpp without speculation | 29.92 | 29.86 | 29.91 | 29.91 | 29.81 | 1.11× |
| llama.cpp DFlash2 Q4_K_M | 28.41 | 19.85 | 17.53 | 38.80 | 13.13 | 0.79× |
| llama.cpp DFlash2 Q8_0 | 26.15 | 18.82 | 17.07 | 38.73 | 12.99 | 0.75× |

Decode time starts at the first streamed content event and ends at the
last. Each throughput cell is the median of two runs. The final column is
the median of the five ratios computed prompt by prompt. GoAI MTP
reported 552 accepted and 170 rejected predictions. The llama.cpp DFlash2
Q4_K_M and Q8_0 arms accepted 772 of 5,712 and 754 of 5,922 proposed tokens.

Both DFlash2 variants fall below the 1.5× implementation threshold for
this workload. The fastest DFlash2 case was structured output at 1.31×
GoAI MTP. GoAI's own non-speculative control was 1.16× its MTP path at
the paired median. [#1906](https://github.com/jxsl13/goai/issues/1906)

## Reproduce

Use the [engine manifest](../internal/benchcompare/qwen35_speculative_engines.example.json)
for the measured revisions, flags, and checkpoint hashes. Set paths for
the GoAI and llama.cpp binaries, the shared GGUF, the two drafters, and
the local Qwen3.5 tokenizer. Match the tokenizer SHA-256
`87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4`
when reproducing this run.

```sh
python internal/benchcompare/qwen35_speculative_compare.py \
  --engines /path/to/engines.json \
  --tokenizer /path/to/tokenizer.json \
  --reference goai-mtp --context 4096 --max-tokens 128 --repeats 2 \
  --output /tmp/qwen35-speculation.json
```

[Target checkpoint](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF/tree/9716a636ee4bddc3fed678220b7a33dd2a4160ae) ·
[DFlash2 drafters](https://huggingface.co/oneiron-dev/Qwen3.5-9B-DFlash2-GGUF/tree/29f18dd6cff53a55cc98bc153954d008e0e9a16a)
