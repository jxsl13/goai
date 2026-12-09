# Sharded Qwen4 GGUF readers on Apple M2 Pro

Using three original Qwen4-35B-A3B Q4_K_M shards, GoAI opened the model and indexed 882 tensor views in **15.302 ms**. The mapped C++ reader using llama.cpp b13120 took **19.170 ms** at the same boundary. Through the independent checks of metadata and tensor descriptors, their medians were **24.948 ms** and **32.915 ms** respectively. These are warm-header, fresh-process results from December 9, 2026 on macOS 27.0.1 arm64.

## Native comparison

| Reader | Open and index (ms) | Consume (ms) | Open through digest (ms) | Process wall (ms) |
|---|---:|---:|---:|---:|
| GoAI `gguf.OpenRawModel` | 15.302 | 9.615 | 24.948 | 30.781 |
| llama.cpp `gguf_init_from_buffer`, read-only mmap | 19.170 | 13.710 | 32.915 | 38.717 |
| llama.cpp `gguf_init_from_file`, header-only control | 42.722 | 13.699 | 56.466 | 61.952 |

Each row is the median of 12 fresh processes. All six orders of the three readers occurred twice, following one excluded warm-up process per reader. The middle half of opening times was 15.021–15.552 ms for GoAI and 19.045–19.301 ms for mapped C++. The C++ harness links the official b13120 Apple Silicon `libggml-base`. Its mapped mode passes each mapped shard directly to the library's buffer parser and retains views of the tensor payloads. Its file mode supplies `gguf_init_params{true, nullptr}` to the file parser and keeps only the descriptors. [Native samples](native.csv) · [Tagged GGUF API](https://github.com/ggml-org/llama.cpp/blob/1352b6e50fec1ad22dbeb400da6966e391ca7d4e/ggml/include/gguf.h)

## Separately paired Python comparison

| Reader | Open and index (ms) | Consume (ms) | Open through digest (ms) | Process wall (ms) |
|---|---:|---:|---:|---:|
| GoAI `gguf.OpenRawModel` | 14.668 | 9.090 | 23.643 | 29.109 |
| Python `gguf.GGUFReader` 0.19.0 | 4,133.697 | 98.467 | 4,234.109 | 4,386.493 |

These medians use the eight measured blocks in the earlier campaign, with one warm-up per reader. The CSV retains the original process slots of its GoAI and Python arms. Compare Python with the GoAI row in this table. The Python process used CPython 3.14.7 and NumPy 2.5.5. Module imports precede its internal open timer and are included in process wall. [Paired samples](go-python.csv) · [gguf 0.19.0 release](https://pypi.org/project/gguf/0.19.0/)

## Timed work and correctness

Before each process, the harness read each shard from its beginning through its aligned header. The model totals 32,897,838,496 file bytes. Header-only reads touched roughly 11 MB. The measurements cover CPU-side opening, metadata consumption and tensor indexing. They exclude cold-disk loading of the complete payload, dequantization, accelerator upload, KV-cache allocation and generation.

1. **Open and index.** GoAI receives the first filename and discovers its siblings. The C++ and Python readers receive all three paths. They validate the split metadata and build a name-indexed tensor inventory. Shard one contains the model metadata and zero tensors. The other shards contribute 118 and 764 tensors.
2. **Consume.** In sorted key order, the drivers hash every typed value in shard one's metadata, including full tokenizer arrays. They hash the tokenizer subset separately. The sorted tensor inventory includes each name, GGML type, rank, dimensions in GGUF order and encoded byte count. The drivers also use typed accessors for counts and representative tokenizer entries. This phase includes each language's canonical serialization and hashing cost.
3. **Process wall.** The parent measures launch through exit, including imports or dynamic linking, output collection, cleanup and the endpoint probes. For each data-view reader, the first and last bytes of two named tensors are checked after the internal timer stops. The C++ header-only control has no payload views. Each “open through digest” value is the median of per-process open plus consume.

All retained runs matched an [independent parser](oracle.py) of the original serialized headers. It verified 63 metadata keys, 248,320 tokens, 247,587 merges, 248,320 token types, 882 tensors and 32,886,833,664 encoded tensor bytes. The two view probes are a spot check. The three original files were independently verified against the byte sizes and LFS SHA-256 values at the pinned Hugging Face revision. The manifest contains those file hashes, the canonical digests and the ordered endpoint digest. No model content is bundled here. [Model revision](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11) · [Manifest](manifest.json)

## Reproduce

The versions below reproduce the December 9 measurements. For a new comparison, resolve the current Go toolchain, llama.cpp release and Python package versions and record their hashes with the new results.

From the repository root, set `MODEL` to the directory containing the three original shards listed in the manifest. The commands create a scratch directory with `mktemp`. The CPU readers use the regular files in place. The full-file verification reads all three shards once outside the timed campaign.

```sh
ROOT=$(git rev-parse --show-toplevel)
E="$ROOT/internal/benchcompare/leadership/evidence/m2-gguf-sharded-readers-20261209"
OUT=$(mktemp -d)
mkdir -p "$OUT/include"
python3 "$E/campaign.py" verify "$MODEL"

git worktree add --detach "$OUT/goai" 833c13d08ab3e718c53005aa9f6a672bb7f1484e
cp "$E/reader.go.txt" "$OUT/reader.go"
(cd "$OUT/goai" && GOTOOLCHAIN=go1.27.5 GOEXPERIMENT=simd CGO_ENABLED=1 \
    go build -o "$OUT/go-reader" "$OUT/reader.go")

TAG=b13120
COMMIT=1352b6e50fec1ad22dbeb400da6966e391ca7d4e
ASSET="llama-$TAG-bin-macos-arm64.tar.gz"
curl -fLSs "https://github.com/ggml-org/llama.cpp/releases/download/$TAG/$ASSET" -o "$OUT/$ASSET"
(cd "$OUT" && echo "9c93ded76e4f61f1cbef6c81bf7b0578280c48c7c2f0c56e53377d3890f71226  $ASSET" | shasum -a 256 -c -)
tar -xzf "$OUT/$ASSET" -C "$OUT"
for header in ggml.h gguf.h; do
    curl -fLSs "https://raw.githubusercontent.com/ggml-org/llama.cpp/$COMMIT/ggml/include/$header" \
        -o "$OUT/include/$header"
done
LIB="$OUT/llama-$TAG"
clang++ -O3 -std=c++17 -I"$OUT/include" "$E/reader.cpp" -L"$LIB" \
    -Wl,-rpath,"$LIB" -lggml-base -o "$OUT/cpp-reader"
python3 "$E/campaign.py" run native --models "$MODEL" --go-reader "$OUT/go-reader" \
    --cpp-reader "$OUT/cpp-reader" --out "$OUT/native.csv"
```

For the separate Python comparison, use a CPython 3.14.7 environment. The runner replays the relative order of the measured GoAI and Python processes. The other two process slots from that historical campaign are omitted. Each emitted row is checked against the manifest; an output path must be new.

```sh
python3.14 -m venv "$OUT/venv"
"$OUT/venv/bin/python" -m pip install gguf==0.19.0 numpy==2.5.5
python3 "$E/campaign.py" run go-python --models "$MODEL" --go-reader "$OUT/go-reader" \
    --python "$OUT/venv/bin/python" --out "$OUT/go-python.csv"
```

To audit the published medians without model files, run the following. Both CSVs use nanoseconds and label each excluded warm-up with block `-1`. Printed columns are open, consume, open through digest and process wall in milliseconds.

```sh
python3 "$E/campaign.py" summary "$E/native.csv"
python3 "$E/campaign.py" summary "$E/go-python.csv"
```
