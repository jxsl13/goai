# Qwen3.5-9B image decoding on M2 Pro

The F16 projector declares a `qwen3vl_merger` vision encoder with 27 blocks,
16 attention heads, 1,152 channels and 16-pixel patches. Its spatial merger
groups four patches into each 4,096-channel language-model embedding.
The decoder inserts those embeddings between the vision delimiter tokens
and applies the checkpoint's multi-axis rotary sections `[11, 11, 10, 0]`.

GoAI revision `32eb997aa` with Go 1.27.5 and llama-mtmd-cli b13171
(`88405c1af`) generated the same greedy response on an M2 Pro using the
same Qwen3.5-9B Q4_K_M model, F16 projector, question and 128 × 96 solid
red image. The twelve projected image tiles formed a 4 × 3 grid. After
the empty thinking block, both responses contained ` Red.` including
the leading space.

| File | SHA-256 |
| --- | --- |
| Qwen3.5-9B-Q4_K_M.gguf | `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8` |
| mmproj-F16.gguf | `f70dc3509053962b0d0d3ee8a7eacebf5d60aa560cad78254ae8698516ae029f` |
| red.png | `5ca891afaa9d5e6a85b44b02d6ab8bf339df1427de5a995f16b630687d839cf2` |

Generate the image with the RGB value `(225, 28, 33)`.

```sh
python3 - <<'PY'
import struct
import zlib
from pathlib import Path

def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

rows = (b"\x00" + bytes([225, 28, 33] * 128)) * 96
png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", 128, 96, 8, 2, 0, 0, 0))
Path("red.png").write_bytes(png + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
PY
```

Set `MODEL` and `PROJECTOR` to the local GGUF paths. The Go test prints
the greedy tokens and decoded text.

```sh
GOAI_QWEN35_VISION_MODEL="$MODEL" \
GOAI_QWEN35_VISION_PROJECTOR="$PROJECTOR" \
GOAI_QWEN35_VISION_IMAGE="$PWD/red.png" \
  go test ./nlp/gpu -run '^TestQwen35ImageCheckpoint$' -count=1 -v
```

The reference uses the same ChatML turn delimiters as the Go fixture.
Verbosity zero retains generated text on b13171.

```sh
template="{% for m in messages %}{{ '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
llama-mtmd-cli -m "$MODEL" --mmproj "$PROJECTOR" --image red.png \
  -p 'What color is most of the picture? Answer with one color word.' \
  --jinja --chat-template "$template" -ngl all -c 1024 --temp 0 --seed 9 \
  -n 24 --no-warmup --log-verbosity 0 --log-colors off --no-log-prefix \
  --no-log-timestamps
```

[Checkpoint and projector files](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/main) ·
[llama.cpp vision CLI](https://github.com/ggml-org/llama.cpp/blob/b13171/tools/mtmd/mtmd-cli.cpp)
