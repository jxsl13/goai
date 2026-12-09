"""Consume metadata through the official gguf.GGUFReader and ReaderField APIs."""
import hashlib
import struct
import sys
import time
from gguf import GGUFReader
u32 = struct.Struct('<I').pack
u64 = struct.Struct('<Q').pack

def string(s):
    if isinstance(s, str):
        s = s.encode('utf-8')
    return u64(len(s)) + s

def scalar(reader, k):
    return reader.fields[k].contents()

def main():
    if len(sys.argv) != 4:
        raise SystemExit('three shard paths required')
    start = time.perf_counter_ns()
    rs = []
    tensors = {}
    expected = 0
    for i, name in enumerate(sys.argv[1:]):
        r = GGUFReader(name, 'r')
        rs.append(r)
        if scalar(r, 'split.no') != i or scalar(r, 'split.count') != 3:
            raise ValueError('bad split index')
        n = scalar(r, 'split.tensors.count')
        if i and expected != n:
            raise ValueError('bad split total')
        expected = n
        for t in r.tensors:
            if t.name in tensors:
                raise ValueError('duplicate tensor')
            tensors[t.name] = t
    if len(tensors) != expected:
        raise ValueError('bad tensor count')
    opened = time.perf_counter_ns()
    meta = rs[0].fields
    keys = sorted((k for k in meta if not k.startswith('GGUF.')))
    all_metadata = bytearray()
    tokenizer = bytearray()
    inventory = bytearray()
    for k in keys:
        f = meta[k]
        typ = int(f.types[0])
        buf = bytearray(u32(typ))
        if typ == 9:
            et = int(f.types[1])
            buf += u32(et)
            buf += u64(len(f.data))
            for idx in f.data:
                item = f.parts[idx]
                raw = item.tobytes()
                if et == 8:
                    buf += u64(len(raw))
                buf += raw
        else:
            raw = f.parts[f.data[0]].tobytes()
            if typ == 8:
                buf += u64(len(raw))
            buf += raw
        record = string(k) + hashlib.sha256(buf).digest()
        all_metadata += record
        if k.startswith('tokenizer.'):
            tokenizer += record
    weight_bytes = 0
    for k in sorted(tensors):
        t = tensors[k]
        inventory += string(k) + u32(int(t.tensor_type)) + u32(len(t.shape))
        for dim in t.shape:
            inventory += u64(int(dim))
        inventory += u64(t.n_bytes)
        weight_bytes += t.n_bytes
    sums = [hashlib.sha256(b).hexdigest() for b in (all_metadata, tokenizer, inventory)]
    ts = meta['tokenizer.ggml.tokens']
    ms = meta['tokenizer.ggml.merges']
    ty = meta['tokenizer.ggml.token_type']
    getraw = lambda f, i: f.parts[f.data[i]].tobytes()
    nt, nm, ny = (len(ts.data), len(ms.data), len(ty.data))
    samples = dict(architecture=scalar(rs[0], 'general.architecture'), blocks=scalar(rs[0], 'qwen4exp.block_count'), tokens=nt, merges=nm, token_types=ny, first_token_hex=getraw(ts, 0).hex(), mid_token_hex=getraw(ts, nt // 2).hex(), last_token_hex=getraw(ts, nt - 1).hex(), mid_merge_hex=getraw(ms, nm // 2).hex(), mid_token_type=ty.contents(ny // 2))
    end = time.perf_counter_ns()
    fields = dict(open_ns=opened - start, consume_ns=end - opened, metadata_sha256=sums[0], tokenizer_sha256=sums[1], tensors_sha256=sums[2], keys=len(keys), tensors=len(tensors), weight_bytes=weight_bytes, **samples)
    for k in ['output.weight', 'per_layer_token_embd.weight']:
        v = memoryview(tensors[k].data).cast('B')
        fields['view_' + k] = bytes([v[0], v[-1]]).hex()
    for k, v in fields.items():
        print(k, v)
if __name__ == '__main__':
    main()
