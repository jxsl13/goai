"""Independent read-only serialization oracle. Reads actual header bytes, not tensor bodies."""
import hashlib, math, struct
# GGUF v3 block sizes (elements, bytes) for F32, Q8_0, Q4_K, IQ4_NL and BF16.
QUANT_LAYOUT = {0: (1, 4), 8: (32, 34), 12: (256, 144), 20: (32, 18), 30: (1, 2)}
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
u32 = struct.Struct('<I').pack
u64 = struct.Struct('<Q').pack

def string(x):
    return u64(len(x)) + x

def inspect(paths):
    first = {}
    tensors = {}
    headers = []
    parts = []
    views = {}
    total = 0
    for part, path in enumerate(paths):
        with path.open('rb') as f:

            def rd(fmt):
                return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))

            def st():
                return f.read(rd('Q')[0])

            def skip(typ, n=1):
                if typ in SIZES:
                    f.seek(n * SIZES[typ], 1)
                elif typ == 8:
                    for _ in range(n):
                        f.seek(rd('Q')[0], 1)
                else:
                    raise ValueError(typ)
            magic, version, nt, nk = rd('4sIQQ')
            assert (magic, version) == (b'GGUF', 3)
            md = {}
            for _ in range(nk):
                k = st()
                start = f.tell()
                typ = rd('I')[0]
                if typ == 9:
                    et, count = rd('IQ')
                    skip(et, count)
                else:
                    skip(typ)
                end = f.tell()
                f.seek(start)
                md[k] = f.read(end - start)
            if part == 0:
                first = md
            assert struct.unpack_from('<H', md[b'split.no'], 4)[0] == part
            assert struct.unpack_from('<H', md[b'split.count'], 4)[0] == len(paths)
            count = struct.unpack_from('<i', md[b'split.tensors.count'], 4)[0]
            table = []
            for _ in range(nt):
                name = st()
                n = rd('I')[0]
                dims = rd('Q' * n)
                typ, offset = rd('IQ')
                block, width = QUANT_LAYOUT[typ]
                assert dims[0] % block == 0
                size = math.prod(dims) // block * width
                assert name not in tensors
                tensors[name] = string(name) + u32(typ) + u32(n) + struct.pack('<' + 'Q' * n, *dims) + u64(size)
                table.append((name, offset, size))
                total += size
            header = f.tell()
            align = struct.unpack_from('<I', md[b'general.alignment'], 4)[0] if b'general.alignment' in md else 32
            dataoff = (header + align - 1) // align * align
            headers.append(dataoff)
            parts.append(dict(tensors=nt, keys=nk, header_bytes=header, data_offset=dataoff, file_bytes=path.stat().st_size))
            for name, offset, size in table:
                if name in (b'output.weight', b'per_layer_token_embd.weight'):
                    f.seek(dataoff + offset)
                    a = f.read(1)
                    f.seek(dataoff + offset + size - 1)
                    b = f.read(1)
                    views['view_' + name.decode()] = (a + b).hex()
    assert len(tensors) == count
    props = b''.join((string(k) + hashlib.sha256(first[k]).digest() for k in sorted(first)))
    tok = b''.join((string(k) + hashlib.sha256(first[k]).digest() for k in sorted(first) if k.startswith(b'tokenizer.')))
    return (dict(metadata_sha256=hashlib.sha256(props).hexdigest(), tokenizer_sha256=hashlib.sha256(tok).hexdigest(), tensors_sha256=hashlib.sha256(b''.join((tensors[k] for k in sorted(tensors)))).hexdigest(), keys=len(first), tensors=len(tensors), weight_bytes=total, **views), parts)
