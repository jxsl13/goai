# Trained float32 CPU prompts and checkpoint layouts

On M2 Pro, the 512-token SmolLM2 float32 prompt took **127.50 ms** with checkpoint-layout weights and the BLAS route, compared with 150.10 ms for legacy loading, 137.82 ms for PyTorch and 137.18 ms for the faster llama.cpp mode. All engines returned the same highest-scoring token at each of the 1,184 tested positions.

The six fixtures use the trained SmolLM2-135M-Instruct checkpoint, three token sequences and prompt lengths from 32 to 512. The measurements cover whole CPU forwards, including the language-model head and all 49,152 vocabulary scores at every position. [Matrix view measurements](matrix.md) · [Run configuration](model-runs.csv) · [All model medians](model.csv)

## M2 Pro comparisons

Each row shows median milliseconds across 36 timed forwards per engine, with 8 Go workers, 8 PyTorch threads and 8 llama.cpp CPU threads. The Go CPU/CPU route uses the ordinary CPU backend for matrix multiply and attention. The BLAS/BLAS route uses the optional native backend for both operations and caps its native threads at four. Both C++ modes leave all model layers and KV data on the CPU and return the complete host-resident logits directly from the context.

| Go route | Prompt | Tokens | Legacy Go | Direct dense Go | Checkpoint Go | PyTorch SDPA | llama.cpp auto | llama.cpp off |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU/CPU | 0 | 32 | 32.26 | 34.37 | 27.76 | 31.26 | 39.68 | 41.78 |
| CPU/CPU | 0 | 128 | 62.53 | 67.13 | 52.06 | 63.20 | 54.76 | 60.72 |
| CPU/CPU | 0 | 256 | 108.31 | 104.17 | 82.47 | 94.33 | 84.60 | 92.17 |
| CPU/CPU | 0 | 512 | 165.73 | 168.25 | 136.60 | 148.27 | 137.30 | 186.72 |
| CPU/CPU | 1 | 128 | 72.18 | 75.41 | 49.88 | 61.29 | 54.85 | 60.73 |
| CPU/CPU | 2 | 128 | 67.38 | 74.32 | 49.92 | 60.26 | 54.72 | 60.77 |
| BLAS/BLAS | 0 | 32 | 31.44 | 33.72 | 26.73 | 30.55 | 38.58 | 41.04 |
| BLAS/BLAS | 0 | 128 | 60.86 | 65.73 | 57.30 | 61.39 | 54.31 | 60.67 |
| BLAS/BLAS | 0 | 256 | 96.40 | 98.14 | 77.97 | 88.23 | 84.16 | 91.89 |
| BLAS/BLAS | 0 | 512 | 150.10 | 152.57 | 127.50 | 137.82 | 137.18 | 186.90 |
| BLAS/BLAS | 1 | 128 | 60.74 | 63.48 | 59.05 | 59.78 | 54.68 | 60.86 |
| BLAS/BLAS | 2 | 128 | 60.45 | 63.46 | 62.64 | 59.80 | 54.82 | 60.81 |

With CPU/CPU, checkpoint-layout Go led PyTorch on 6/6 fixture medians and led PyTorch and both C++ modes together on 6/6. It led all three in 68/72 paired launch orders across the fixtures.

With BLAS/BLAS, checkpoint-layout Go led PyTorch on 5/6 fixture medians and led PyTorch and both C++ modes together on 3/6. It led all three in 44/72 paired launch orders across the fixtures.

A separate eight-order run of the ordinary CPU route measured 135.58 ms for 512 tokens, versus 165.12 ms for legacy Go and 137.00 ms for PyTorch. The two held-out 128-token inputs took 49.94 and 49.81 ms for checkpoint Go, versus 59.75 and 59.69 ms for PyTorch. Using CPU matrix multiply with BLAS attention and a four-thread native cap moved those two Go medians to 60.65 and 63.03 ms. Provider and worker choices affect the result. [Per-launch timings and numerical checks](model-samples.csv)

## Linux CPU comparisons

Each entry below is a separate four-worker Linux run on revision `1d7cf81c`. Both Go routes use CPU attention. The BLAS matrix route uses OpenBLAS. The host allocation may differ between jobs on the same runner label. Each fixture and engine has 24 timed forwards.

| Host | Go matmul | 512-token legacy Go ms | Dense Go ms | Checkpoint Go ms | PyTorch ms | Checkpoint faster than PyTorch |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AMD EPYC 7763 | CPU | 1224.91 | 1226.56 | 1376.07 | 1214.83 | 0/6 |
| Xeon 6975P-C | BLAS | 816.95 | 811.19 | 820.98 | 510.34 | 0/6 |
| Neoverse-N2 | CPU | 937.81 | 941.96 | 1007.41 | 918.84 | 0/6 |
| Neoverse-V3 | BLAS | 1171.62 | 1166.27 | 1163.04 | 894.29 | 1/6 |

The Linux CPU backend materializes checkpoint-order weights on these hosts. Direct float32 loading also supports dense projections, which prepare the transpose once during loading. The CSVs include both revisions and every Linux prompt. [Loader workflow](https://github.com/jxsl13/goai/actions/runs/47449566722) · [Combined runtime workflow](https://github.com/jxsl13/goai/actions/runs/47509588746)

## Load time and memory

Eight separate M2 Pro processes per Go layout measured the full load from local files, including configuration and safetensors parsing. Preparation starts after the safetensors reader returns. Allocated bytes are cumulative Go heap allocations during the load. Live heap is the process heap after a garbage collection, with the prepared model reachable. These figures exclude the later digest and forward measurements.

| Go layout | Load ms | Prepare ms | Cumulative MiB | Live heap MiB |
| --- | ---: | ---: | ---: | ---: |
| legacy | 708.2 | 677.7 | 2120.4 | 621.7 |
| dense | 175.8 | 145.2 | 878.1 | 621.7 |
| checkpoint | 118.8 | 88.2 | 878.1 | 621.7 |

Legacy uses `LlamaFromHF` and casts its float64 parameters to float32. Direct dense and checkpoint use `LlamaFromHFWithOptions` with `Dtype: tensor.F32`. Setting `KeepProjectionLayout: true` retains projection rows in their original physical order. All three construct independently owned weights with the same logical shape and float32 parameter digest. [Loader API](../../../../../nlp/llama_hf.go) · [Load medians](load.csv) · [Individual process loads](load-samples.csv)

## Quality and replay

The Go loader digests were identical across all 408 measured loads. The dense and legacy logits were byte-identical. The minimum full-vocabulary cosine for checkpoint Go was 1.000000000000 and the minimum for llama.cpp was 0.999998707085, relative to legacy Go. All tested engines agreed on the top token for all six inputs in each run. Each comparison verifies the six warm-up outputs from each engine. [Checkpoint and loader-worker identifiers](m2-loader-host.txt) · [Token digests](tokens.csv) · [Prompt token IDs](../../../../../testdata/smollm2_dense_prompts.json) · [Worst observed errors per fixture and engine](model.csv)

The four-engine comparison uses eight balanced launch orders. The six-engine comparison rotates and reverses the order over twelve launches per engine. Each process runs one warm-up and three timed forwards per fixture. Time includes the complete model forward through host-ready float32 logits. All engines start each forward without prompt history. llama.cpp clears KV state before timing, synchronizes within timing and returns its context-owned contiguous output. PyTorch uses eager inference mode, float32 and SDPA with `use_cache=False`. Fixture creation, output-file I/O and numerical comparisons take place outside the timed interval. The results describe these single-request prompts.

The checkpoint revision is `12fd25f77366fa6b3b4b768ec3050bf629380bac`. Its direct float32 GGUF export matched all 134,515,008 logical values across 272 tensors in the safetensors source. The Go parameter digest, with shapes and the separately owned output head, was `a8f837e3550a8fc74405e0e56d1a5f93fc4d6d2a78e01ef8e19a5c9706cddc32`. The C++ worker used llama.cpp v1.1.1, commit `1579b02545274244eb159d204218d8dfab37baf0`, and the b12977 macOS arm64 library release. All Go builds used Go 1.27.4. The Python controls used PyTorch 2.15.0, Transformers 5.25.1 and NumPy 2.5.5. [Checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) · [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1) · [M2 binaries](m2-views-host.txt) · [C++ binaries](m2-llamacpp-host.txt)

From a checkout containing the benchmark worker, set `MODEL_DIR` to the pinned Hugging Face model, `GGUF` to its direct float32 export, `upstream` to the llama.cpp v1.1.1 source directory, and `libdir` to the extracted release library directory. The float32 output file SHA-256 is `27c3dfb4fbcc5f2d59defad4291cfdce6f627585bcc48e78b4ebda1c19380f9b`. To replay the other M2 route, use `--matmul cpu --attention cpu --blas-threads 8`.

```sh
export GOTOOLCHAIN=go1.27.4 CGO_ENABLED=1 GOEXPERIMENT=simd
python "$upstream/convert_hf_to_gguf.py" "$MODEL_DIR" --outtype f32 --outfile "$GGUF"
GOAI_DENSE_MODEL="$MODEL_DIR" GOAI_DENSE_GGUF="$GGUF" go test -count=1 -run '^TestDenseGGUFMatchesHF$' -v ./internal/benchcompare
clang++ -O3 -std=c++17 -I"$upstream/include" -I"$upstream/ggml/include" -I"$upstream/vendor" \
  testdata/bench_smollm2_llamacpp.cpp -L"$libdir" -Wl,-rpath,"$libdir" -lllama -lggml -lggml-base -o /tmp/smol-cpp
go build -tags blas -o /tmp/smol-go ./testdata/cpu_prompt_model/goai.go
OPENBLAS_NUM_THREADS=1 python testdata/cpu_prompt_model/compare.py --workers 8 --blas-threads 4 \
  --compare-layouts --matmul blas --attention blas --model-dir "$MODEL_DIR" --go /tmp/smol-go \
  --cpp /tmp/smol-cpp --libdir "$libdir" --gguf "$GGUF" --output results.csv
```
