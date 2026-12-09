"""Add two inference-only tokenizer metadata values while verifying all tensor bytes."""

import hashlib, io, json, math, struct, sys
from pathlib import Path

src, dst = map(Path, sys.argv[1:3])


def encoded(s):
    v = s.encode()
    return struct.pack("<Q", len(v)) + v


def parse(data):
    b = io.BytesIO(data)
    read = lambda fmt: struct.unpack("<" + fmt, b.read(struct.calcsize("<" + fmt)))[0]

    def string():
        return b.read(read("Q")).decode()

    def val(t):
        if t == 8:
            return string()
        if t == 9:
            sub = read("I")
            return [val(sub) for _ in range(read("Q"))]
        return read(
            {
                0: "B",
                1: "b",
                2: "H",
                3: "h",
                4: "I",
                5: "i",
                6: "f",
                7: "?",
                10: "Q",
                11: "q",
                12: "d",
            }[t]
        )

    assert b.read(4) == b"GGUF" and read("I") == 3
    nt, nk = read("Q"), read("Q")
    kv = {}
    for _ in range(nk):
        k = string()
        kv[k] = val(read("I"))
    meta_end = b.tell()
    tensors = []
    for _ in range(nt):
        name = string()
        dims = [read("Q") for _ in range(read("I"))]
        qt = read("I")
        off = read("Q")
        tensors.append((name, dims, qt, off))
    desc_end = b.tell()
    alignment = kv.get("general.alignment", 32)
    base = (b.tell() + alignment - 1) // alignment * alignment
    rec = {}
    for name, dims, qt, off in tensors:
        n = math.prod(dims)
        blocks, bytes_per_block = {
            0: (1, 4),
            1: (1, 2),
            2: (32, 18),
            8: (32, 34),
            12: (256, 144),
        }[qt]
        assert n % blocks == 0
        size = n // blocks * bytes_per_block
        v = memoryview(data)[base + off : base + off + size]
        assert len(v) == size
        rec[name] = dict(
            dims=dims,
            qt=qt,
            offset=off,
            size=size,
            sha256=hashlib.sha256(v).hexdigest(),
        )
    return kv, base, meta_end, desc_end, rec


original = src.read_bytes()
meta, data, ini, end, tensors = parse(original)
assert meta["general.architecture"] == "llama"
nv = tensors["token_embd.weight"]["dims"][1]
assert nv == 4096 and len(tensors) > 30
add = (
    encoded("tokenizer.ggml.model")
    + struct.pack("<I", 8)
    + encoded("none")
    + encoded("llama.vocab_size")
    + struct.pack("<II", 4, nv)
)
assert not {"tokenizer.ggml.model", "llama.vocab_size"} & set(meta)
patched = (
    original[:16]
    + struct.pack("<Q", len(meta) + 2)
    + original[24:ini]
    + add
    + original[ini:end]
)
alignment = meta.get("general.alignment", 32)
patched += bytes(-len(patched) % alignment) + original[data:]
dst.write_bytes(patched)
meta2, data2, _, _, tensors2 = parse(dst.read_bytes())
assert tensors2 == tensors and original[data:] == patched[data2:]
assert meta2 == dict(meta, **{"tokenizer.ggml.model": "none", "llama.vocab_size": nv})
record = dict(
    source=src.name,
    copy=dst.name,
    source_sha256=hashlib.sha256(original).hexdigest(),
    copy_sha256=hashlib.sha256(patched).hexdigest(),
    source_data_offset=data,
    copy_data_offset=data2,
    payload_bytes=len(original) - data,
    payload_sha256=hashlib.sha256(original[data:]).hexdigest(),
    metadata=meta2,
    tensors=tensors,
)
(dst.parent / "fixture.json").write_text(json.dumps(record, indent=2))
print(
    f"{len(tensors)} identical descriptors and tensor payloads, {len(original) - data:,} identical GGUF data bytes"
)
