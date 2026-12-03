# Resident weight cache across decoder reloads

Six fresh-process pairs alternated GoAI at `15ea1972` and the corrected
cache on a 32 GiB Apple M2 Pro running macOS 27.0.1. Both used Go 1.27.4,
SIMD, cgo and a four-billion-byte cache budget. Each process loaded the
TinyLlama-1.1B Q4_K_M host model once, then created and released three
separate Metal decoders with f16 KV. The test warmed each decoder with a
64-token prompt and timed eight synchronized forwards without downloading
logits. Model loading and the warmup were outside the timed interval.

| Decoder in one process | Previous ms | Updated ms | Previous cache bytes after release | Updated cache bytes after release |
|---:|---:|---:|---:|---:|
| 1 | 35.471 | 35.428 | 1,755,316,224 | 0 |
| 2 | 35.483 | 35.435 | 3,510,632,448 | 0 |
| 3 | 55.082 | 35.423 | 3,892,314,112 | 0 |

The table gives medians of the six campaign medians. All 36 warmup logit
vectors had the same SHA-256 digest. The old cache retained the expansions
of closed weights and later decoder instances ran out of budget for their
own expansions. The updated cache releases those reservations when their
owner closes. A command buffer retains the resources needed by already
recorded work through execution. [All 288 observations](samples.csv).

The regression test also discards the first command that would fill an
expansion. On the preceding revision, the next forward read zero in an
output element whose reference value was 10. The corrected cache records a
new fill when required, can reuse a fill within the same command buffer,
and publishes readiness after successful GPU completion. Two independent
recorders are checked in reverse submission order.

## Reproduction

The model SHA-256 was
`9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`.
Run from the repository root with the selected GGUF available locally.

```sh
export CGO_ENABLED=1 GOEXPERIMENT=simd GOTOOLCHAIN=go1.27.4
export GOAI_TINYLLAMA_GGUF=/path/to/tinyllama-1.1b-q4km.gguf
git worktree add --detach /tmp/goai-cache-before 15ea1972
cp llamagpu/weight_cache_reload_test.go /tmp/goai-cache-before/llamagpu/
(cd /tmp/goai-cache-before && GOAI_WEIGHT_RELOAD_CSV=/tmp/cache-before.csv go test -count=1 -run '^TestTinyLlamaWeightCacheReload$' ./llamagpu)
GOAI_WEIGHT_RELOAD_CSV=/tmp/cache-current.csv go test -count=1 -run '^TestTinyLlamaWeightCacheReload$' ./llamagpu
```
