# TinyLlama Metal context sweep on M2 Pro

Three independent processes ran the TinyLlama-1.1B Q4_K_M workload on a
32 GiB M2 Pro with macOS 27.0.1. GoAI used Go 1.27.4 with cgo and SIMD.
llama.cpp v1.1.0 used b12774, commit `171527522`, full Metal offload, f16
K/V and automatic Flash Attention. Both read the same GGUF (SHA-256
`9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`).

For every shape GoAI warms the forward pass, then measures it six times.
Three live llama-bench samples before the timed GoAI block and three after
it bracket thermal and background variation. Decode pre-fills the requested
prefix outside the timed interval in both engines. Tokenization, sampling
and host logits copies are outside the timed boundary. The engines use
different synthetic token IDs. This is steady-state throughput for a dense
model on one desktop.

| Operation | Tokens | Prefix tokens | GoAI tok/s | llama.cpp tok/s | GoAI/llama.cpp by campaign |
|---|---:|---:|---:|---:|---|
| decode | 64 | 0 | 186.4 | 192.8 | 0.954, 1.026, 0.995 |
| decode | 64 | 128 | 192.4 | 188.7 | 1.020, 1.022, 1.026 |
| decode | 64 | 512 | 191.0 | 184.5 | 1.039, 1.029, 1.033 |
| decode | 64 | 1024 | 181.0 | 179.2 | 1.021, 1.008, 1.010 |
| decode | 64 | 1536 | 176.4 | 173.7 | 1.015, 1.009, 1.013 |
| prefill | 16 | 0 | 507.0 | 998.4 | 0.509, 0.507, 0.507 |
| prefill | 32 | 0 | 1039.4 | 1434.5 | 0.726, 0.723, 0.723 |
| prefill | 64 | 0 | 1730.0 | 1819.4 | 0.945, 0.954, 0.950 |
| prefill | 128 | 0 | 1926.7 | 2008.0 | 0.953, 0.958, 0.966 |
| prefill | 256 | 0 | 2138.4 | 2140.5 | 0.999, 0.998, 1.004 |
| prefill | 512 | 0 | 2156.7 | 2219.1 | 0.972, 0.970, 0.973 |
| prefill | 1024 | 0 | 2129.4 | 2148.4 | 0.991, 0.991, 0.991 |
| prefill | 2048 | 0 | 1999.1 | 2014.1 | 0.993, 0.993, 0.992 |

Throughput columns are medians of the three campaign medians. At every
nonempty decode depth GoAI led in all three campaigns. llama.cpp led every
16-, 32-, 64- and 128-token prefill campaign. The empty-context decode
winner varied across campaigns. The [468 numeric samples](samples.csv)
preserve the individual rates from which all table cells were calculated.

Reproduce with the selected `llama-bench` binary on PATH.

```sh
GOEXPERIMENT=simd GOAI_TINYLLAMA_GGUF=/path/to/tinyllama.gguf go test -count=1 -v -run '^TestTinyLlamaVsLlamaCpp$' ./llamagpu
```
