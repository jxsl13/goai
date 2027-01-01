// Package safetensors reads and writes the HuggingFace safetensors format
// (§T19, §R7): u64-LE header length, JSON header mapping tensor names to
// {dtype, shape, data_offsets}, then the raw little-endian C-order data
// section. Offsets are validated strictly — they must tile the data section
// exactly with no gaps or overlaps, mirroring the reference implementation.
//
// Writing supports F32, F64, F16, BF16. The 16-bit floats are stored verbatim
// as their raw little-endian uint16 bits, so they round-trip bit-exactly with
// no widening. Writing is deterministic: names are emitted in sorted order
// with contiguous offsets.
//
// Loading additionally accepts every remaining dtype of the official spec and
// WIDENS it (§T577), because the tensor layer has no integer/FP8 storage:
// F8_E4M3 and F8_E5M2 (DeepSeek-V3-class FP8 checkpoints) decode exactly to
// F32 — see fp8.go; BOOL (0→0, nonzero→1), I8, U8, I16 and U16 widen exactly
// to F32; I32 and U32 widen exactly to F64; I64 and U64 widen to F64, which is
// exact up to 2^53 (beyond that the nearest representable is taken — token
// ids, masks and index tensors are far below this).
//
// Further reading: the official safetensors format specification (huggingface/safetensors) — the defining reference for this format (file formats have no paper, SPEC V16).
//
// In plain terms: safetensors is the HuggingFace standard for storing model weights — a simple, safe layout (a JSON table of contents plus raw numbers) that cannot execute code when loaded, unlike Python pickles.
package safetensors

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"unsafe"

	"github.com/jxsl13/goai/tensor"
)

// nativeLittleEndian reports whether the host stores multi-byte scalars
// little-endian. The safetensors data section is little-endian on disk, so on
// such hosts (every platform GoAI targets) the raw bytes already match the
// in-memory layout of an F32/F64/F16/BF16 tensor and loading a verbatim-bit
// dtype is a single bulk copy rather than a per-element decode. Big-endian
// hosts fall back to the element-wise path, so the result is identical either way.
var nativeLittleEndian = func() bool {
	var x uint16 = 1
	return *(*byte)(unsafe.Pointer(&x)) == 1
}()

// rawCopyLE bulk-copies verbatim little-endian source bytes into the backing
// store of a numeric destination slice, collapsing a per-element decode loop
// into one memmove. elemSize is the byte width of one T. It is a no-op that
// returns false on a big-endian host or an empty slice, signalling the caller
// to fall back to the element-wise decode (correctness on any byte order).
func rawCopyLE[T any](dst []T, src []byte, elemSize int) bool {
	if !nativeLittleEndian || len(dst) == 0 {
		return false
	}
	copy(unsafe.Slice((*byte)(unsafe.Pointer(&dst[0])), len(dst)*elemSize), src)
	return true
}

// verbatimStorageBytes returns the raw backing bytes of t's storage for the
// verbatim-bit dtypes (F32/F64/F16/BF16), whose on-disk little-endian layout
// equals their in-memory layout, so the data section streams straight in with
// no decode. It returns nil for the widening dtypes (FP8/int/bool), which must
// decode element-wise, and a non-nil empty slice for a zero-element tensor. The
// returned slice aliases the tensor's storage, so it is only safe to fill while
// t is being constructed (as Load does).
func verbatimStorageBytes(t *tensor.Tensor, dtype string) []byte {
	switch dtype {
	case "F32":
		s := t.Storage().F32()
		if len(s) == 0 {
			return []byte{}
		}
		return unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*4)
	case "F64":
		s := t.Storage().F64()
		if len(s) == 0 {
			return []byte{}
		}
		return unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*8)
	case "F16", "BF16":
		s := t.Storage().U16()
		if len(s) == 0 {
			return []byte{}
		}
		return unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*2)
	}
	return nil
}

// maxHeaderSize mirrors the reference implementation's 100 MB header cap.
const maxHeaderSize = 100 * 1024 * 1024

type entry struct {
	Dtype       string `json:"dtype"`
	Shape       []int  `json:"shape"`
	DataOffsets [2]int `json:"data_offsets"`
}

func dtypeName(d tensor.Dtype) (string, error) {
	switch d {
	case tensor.F32:
		return "F32", nil
	case tensor.F64:
		return "F64", nil
	case tensor.F16:
		return "F16", nil
	case tensor.BF16:
		return "BF16", nil
	default:
		return "", fmt.Errorf("safetensors: unsupported dtype %v", d)
	}
}

// fileDtype describes how one on-disk dtype loads: its per-element byte size
// in the data section and the tensor dtype it widens into (§T577).
type fileDtype struct {
	size int
	out  tensor.Dtype
}

func dtypeOf(name string) (fileDtype, error) {
	switch name {
	case "F32":
		return fileDtype{4, tensor.F32}, nil
	case "F64":
		return fileDtype{8, tensor.F64}, nil
	case "F16":
		return fileDtype{2, tensor.F16}, nil
	case "BF16":
		return fileDtype{2, tensor.BF16}, nil
	case "F8_E4M3", "F8_E5M2", "BOOL", "I8", "U8":
		return fileDtype{1, tensor.F32}, nil
	case "I16", "U16":
		return fileDtype{2, tensor.F32}, nil
	case "I32", "U32":
		return fileDtype{4, tensor.F64}, nil
	case "I64", "U64":
		return fileDtype{8, tensor.F64}, nil
	default:
		return fileDtype{}, fmt.Errorf("safetensors: unsupported dtype %q", name)
	}
}

// validateTensorEntry checks every allocation-driving field of one tensor entry and returns its
// decoded storage description. It deliberately computes the element product in uint64 with a
// division-before-multiply guard: Shape.Numel cannot be called safely until hostile dimensions
// have passed this check.
func validateTensorEntry(name string, e entry) (fileDtype, tensor.Shape, int, error) {
	dt, err := dtypeOf(e.Dtype)
	if err != nil {
		return fileDtype{}, nil, 0, fmt.Errorf("%w (tensor %q)", err, name)
	}
	shape := tensor.Shape(e.Shape)
	if !shape.IsValid() {
		return fileDtype{}, nil, 0, fmt.Errorf("safetensors: tensor %q: invalid shape %v", name, e.Shape)
	}
	const maxDim = uint64(1 << 40)
	numel := uint64(1)
	for _, dv := range shape {
		if uint64(dv) > maxDim {
			return fileDtype{}, nil, 0, fmt.Errorf("safetensors: tensor %q dim %d exceeds cap", name, dv)
		}
		if dv != 0 && numel > maxDim/uint64(dv) {
			return fileDtype{}, nil, 0, fmt.Errorf("safetensors: tensor %q element count exceeds cap", name)
		}
		numel *= uint64(dv)
	}
	begin, end := e.DataOffsets[0], e.DataOffsets[1]
	if begin < 0 || end < begin {
		return fileDtype{}, nil, 0, fmt.Errorf("safetensors: tensor %q: bad data_offsets %v", name, e.DataOffsets)
	}
	want64 := numel * uint64(dt.size)
	if uint64(end-begin) != want64 {
		return fileDtype{}, nil, 0, fmt.Errorf("safetensors: tensor %q: %d bytes ≠ shape %v × %s", name, end-begin, shape, e.Dtype)
	}
	if want64 > uint64(^uint(0)>>1) {
		return fileDtype{}, nil, 0, fmt.Errorf("safetensors: tensor %q: %d-byte storage exceeds platform address space", name, want64)
	}
	return dt, shape, int(want64), nil
}

// decodeTensorData converts exactly one already-validated on-disk tensor payload into t. The
// verbatim little-endian dtypes normally bypass this function and bulk-copy into storage; this is
// the shared widening and big-endian fallback used by both full and single-tensor loading.
func decodeTensorData(t *tensor.Tensor, dtype string, src []byte) {
	switch dtype {
	case "F32":
		dst := t.Storage().F32()
		if !rawCopyLE(dst, src, 4) {
			for i := range dst {
				dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(src[i*4:]))
			}
		}
	case "F64":
		dst := t.Storage().F64()
		if !rawCopyLE(dst, src, 8) {
			for i := range dst {
				dst[i] = math.Float64frombits(binary.LittleEndian.Uint64(src[i*8:]))
			}
		}
	case "F16", "BF16":
		dst := t.Storage().U16()
		if !rawCopyLE(dst, src, 2) {
			for i := range dst {
				dst[i] = binary.LittleEndian.Uint16(src[i*2:])
			}
		}
	case "F8_E4M3":
		dst := t.Storage().F32()
		for i, b := range src {
			dst[i] = f8e4m3Table[b]
		}
	case "F8_E5M2":
		dst := t.Storage().F32()
		for i, b := range src {
			dst[i] = f8e5m2Table[b]
		}
	case "BOOL":
		dst := t.Storage().F32()
		for i, b := range src {
			if b != 0 {
				dst[i] = 1
			}
		}
	case "I8":
		dst := t.Storage().F32()
		for i, b := range src {
			dst[i] = float32(int8(b))
		}
	case "U8":
		dst := t.Storage().F32()
		for i, b := range src {
			dst[i] = float32(b)
		}
	case "I16":
		dst := t.Storage().F32()
		for i := range dst {
			dst[i] = float32(int16(binary.LittleEndian.Uint16(src[i*2:])))
		}
	case "U16":
		dst := t.Storage().F32()
		for i := range dst {
			dst[i] = float32(binary.LittleEndian.Uint16(src[i*2:]))
		}
	case "I32":
		dst := t.Storage().F64()
		for i := range dst {
			dst[i] = float64(int32(binary.LittleEndian.Uint32(src[i*4:])))
		}
	case "U32":
		dst := t.Storage().F64()
		for i := range dst {
			dst[i] = float64(binary.LittleEndian.Uint32(src[i*4:]))
		}
	case "I64":
		dst := t.Storage().F64()
		for i := range dst {
			dst[i] = float64(int64(binary.LittleEndian.Uint64(src[i*8:])))
		}
	case "U64":
		dst := t.Storage().F64()
		for i := range dst {
			dst[i] = float64(binary.LittleEndian.Uint64(src[i*8:]))
		}
	}
}

// Save writes tensors (and optional string metadata) to w. Deterministic:
// sorted names, contiguous offsets, header padded to 8 bytes with spaces.
func Save(w io.Writer, tensors map[string]*tensor.Tensor, meta map[string]string) error {
	names := make([]string, 0, len(tensors))
	for n := range tensors {
		names = append(names, n)
	}
	sort.Strings(names)

	// Keep contiguous views, including nonzero offsets. Materialize
	// strided inputs once before streaming their logical payload.
	header := make(map[string]any, len(tensors)+1)
	if len(meta) > 0 {
		header["__metadata__"] = meta
	}
	contig := make([]*tensor.Tensor, len(names))
	offset := 0
	for i, n := range names {
		t := tensors[n]
		if !t.IsContiguous() {
			t = t.Contiguous()
		}
		contig[i] = t
		dn, err := dtypeName(t.Dtype())
		if err != nil {
			return fmt.Errorf("%w (tensor %q)", err, n)
		}
		size := t.Numel() * t.Dtype().Size()
		header[n] = entry{Dtype: dn, Shape: append([]int{}, t.Shape()...), DataOffsets: [2]int{offset, offset + size}}
		offset += size
	}

	hj, err := json.Marshal(header) // Go maps marshal key-sorted → deterministic
	if err != nil {
		return fmt.Errorf("safetensors: marshal header: %w", err)
	}
	if pad := (8 - (len(hj) % 8)) % 8; pad > 0 {
		hj = append(hj, bytes.Repeat([]byte{' '}, pad)...)
	}
	var length [8]byte
	binary.LittleEndian.PutUint64(length[:], uint64(len(hj)))
	if err := writeBytes(w, length[:]); err != nil {
		return err
	}
	if err := writeBytes(w, hj); err != nil {
		return err
	}
	for _, t := range contig {
		if t.Numel() == 0 {
			continue
		}
		dt := t.Dtype()
		if nativeLittleEndian {
			name, _ := dtypeName(dt)
			data := verbatimStorageBytes(t, name)
			start := t.Offset() * dt.Size()
			end := start + t.Numel()*dt.Size()
			if err := writeBytes(w, data[start:end:end]); err != nil {
				return err
			}
			continue
		}
		if err := writeConverted(w, t); err != nil {
			return err
		}
	}
	return nil
}

// Bound each write even for multi-gigabyte projections. io.Writer
// consumes the bytes synchronously and must not modify or retain them.
func writeBytes(w io.Writer, data []byte) error {
	const maxWrite = 16 << 20
	for len(data) > 0 {
		n := min(len(data), maxWrite)
		written, err := w.Write(data[:n:n])
		if err != nil {
			return err
		}
		if written != n {
			return io.ErrShortWrite
		}
		data = data[n:]
	}
	return nil
}

// Big-endian hosts need a bounded conversion buffer.
func writeConverted(w io.Writer, t *tensor.Tensor) error {
	width := t.Dtype().Size()
	buf := make([]byte, min(256<<10, t.Numel()*width))
	end := t.Offset() + t.Numel()
	for start := t.Offset(); start < end; {
		stop := min(start+len(buf)/width, end)
		switch t.Dtype() {
		case tensor.F32:
			for i, v := range t.Storage().F32()[start:stop] {
				binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
			}
		case tensor.F64:
			for i, v := range t.Storage().F64()[start:stop] {
				binary.LittleEndian.PutUint64(buf[i*8:], math.Float64bits(v))
			}
		case tensor.F16, tensor.BF16:
			for i, v := range t.Storage().U16()[start:stop] {
				binary.LittleEndian.PutUint16(buf[i*2:], v)
			}
		}
		if err := writeBytes(w, buf[:(stop-start)*width]); err != nil {
			return err
		}
		start = stop
	}
	return nil
}

// SaveFile writes tensors to path.
func SaveFile(path string, tensors map[string]*tensor.Tensor, meta map[string]string) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	//perfscan:ignore PS3029 SaveFile write path, one-time export
	if err := Save(f, tensors, meta); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// Load reads all tensors and metadata from r.
// Load reads safetensors from a stream. The stream length is unknown, so a
// hostile header claiming huge data_offsets is bounded only by the per-dim cap;
// prefer [LoadFile], which cross-checks the declared offsets against the real
// file size and refuses to allocate a tensor the file cannot contain.
func Load(r io.Reader) (map[string]*tensor.Tensor, map[string]string, error) {
	return loadFrom(r, -1)
}

// loadFrom is the core reader. fileSize is the underlying file's total size in
// bytes, or -1 for a stream of unknown length. When known, a tensor's declared
// data-offset end may not exceed the file's payload capacity, so an 80-byte file
// claiming a 1 GiB tensor errors before tensor.New rather than allocating it from
// untrusted input (§B-DoS).
func loadFrom(r io.Reader, fileSize int64) (map[string]*tensor.Tensor, map[string]string, error) {
	var hlen uint64
	if err := binary.Read(r, binary.LittleEndian, &hlen); err != nil {
		return nil, nil, fmt.Errorf("safetensors: read header length: %w", err)
	}
	if hlen > maxHeaderSize {
		return nil, nil, fmt.Errorf("safetensors: header size %d exceeds cap %d", hlen, maxHeaderSize)
	}
	// Payload begins after the 8-byte length field and the header. When the file
	// size is known, no tensor's declared end offset may reach past it.
	availPayload := int64(-1)
	if fileSize >= 0 {
		availPayload = fileSize - 8 - int64(hlen)
	}
	hbuf := make([]byte, hlen)
	if _, err := io.ReadFull(r, hbuf); err != nil {
		return nil, nil, fmt.Errorf("safetensors: read header: %w", err)
	}

	var raw map[string]json.RawMessage
	if err := json.Unmarshal(hbuf, &raw); err != nil {
		return nil, nil, fmt.Errorf("safetensors: parse header: %w", err)
	}
	var meta map[string]string
	if m, ok := raw["__metadata__"]; ok {
		if err := json.Unmarshal(m, &meta); err != nil {
			return nil, nil, fmt.Errorf("safetensors: parse __metadata__: %w", err)
		}
		delete(raw, "__metadata__")
	}

	// Parse entries and validate strictly: sizes match shape·dtype, and the
	// offsets tile the data section exactly (no gaps, no overlaps). The data
	// section streams directly into tensor storage. A file can fill
	// disjoint destinations in parallel once their offsets are validated.
	// An arbitrary reader still supplies the data in offset order (§T723).
	type namedEntry struct {
		name string
		e    entry
	}
	entries := make([]namedEntry, 0, len(raw))
	for name, msg := range raw {
		var e entry
		if err := json.Unmarshal(msg, &e); err != nil {
			return nil, nil, fmt.Errorf("safetensors: tensor %q: %w", name, err)
		}
		entries = append(entries, namedEntry{name, e})
	}
	// Sort by (begin, end): zero-size tensors share their begin with the next
	// tensor's, so the end tie-break keeps them ahead of it (§B21).
	//perfscan:ignore PS3002,PS6009 one-time load sort over ~N tensors by int offset | one-time load sort, swapper alloc negligible
	sort.Slice(entries, func(i, j int) bool {
		a, b := entries[i].e.DataOffsets, entries[j].e.DataOffsets
		if a[0] != b[0] {
			return a[0] < b[0]
		}
		return a[1] < b[1]
	})

	out := make(map[string]*tensor.Tensor, len(entries))
	// Only file loads have a known payload size and support
	// parallel positional reads. Load(io.Reader) remains sequential.
	var file *os.File
	var batch []fileRange
	dataStart := int64(8 + hlen)
	if parallelRead(availPayload) {
		file, _ = r.(*os.File)
	}
	cursor := 0
	var buf []byte // reused scratch for the decode fallback (widening / big-endian)
	for _, ne := range entries {
		e := ne.e
		dt, shape, want, err := validateTensorEntry(ne.name, e)
		if err != nil {
			return nil, nil, err
		}
		begin, end := e.DataOffsets[0], e.DataOffsets[1]
		if begin != cursor {
			return nil, nil, fmt.Errorf("safetensors: tensor %q: offset %d leaves gap/overlap at %d", ne.name, begin, cursor)
		}
		// DoS guard: when the file size is known, this tensor's declared data
		// cannot extend past the file. Without it a tiny file with a huge declared
		// tensor allocates the whole tensor (measured: 1 GiB from a 79-byte file)
		// before the read discovers the EOF.
		if availPayload >= 0 && int64(end) > availPayload {
			return nil, nil, fmt.Errorf("safetensors: tensor %q: data ends at %d but the file holds only %d bytes of payload — refusing to allocate from a malformed file", ne.name, end, max(availPayload, 0))
		}
		t := tensor.New(dt.out, shape)
		// Verbatim little-endian values need no intermediate buffer.
		if bv := verbatimStorageBytes(t, e.Dtype); bv != nil && nativeLittleEndian {
			if file != nil {
				batch = appendRanges(batch, ne.name, bv, dataStart+int64(begin))
				if len(batch) >= 64 {
					if err := readRanges(file, batch); err != nil {
						return nil, nil, err
					}
					batch = batch[:0]
				}
			} else if _, err := io.ReadFull(r, bv); err != nil {
				return nil, nil, fmt.Errorf("safetensors: tensor %q: read data: %w", ne.name, err)
			}
			out[ne.name] = t
			cursor = end
			continue
		}
		// Fallback: read this tensor's bytes into reusable scratch, then decode —
		// the widening dtypes (FP8/int/bool), or verbatim bits on a big-endian host.
		if cap(buf) < want {
			buf = make([]byte, want)
		}
		src := buf[:want]
		if file != nil {
			_, err = file.ReadAt(src, dataStart+int64(begin))
		} else {
			_, err = io.ReadFull(r, src)
		}
		if err != nil {
			return nil, nil, fmt.Errorf("safetensors: tensor %q: read data: %w", ne.name, err)
		}
		decodeTensorData(t, e.Dtype, src)
		out[ne.name] = t
		cursor = end
	}
	// No bytes may follow the last tensor: the offsets must tile the data section
	// exactly. Probe for a trailing byte (streaming replacement for the old
	// cursor!=len(data) check).
	var probe [1]byte
	var n int
	if file != nil {
		if len(batch) > 0 {
			if err := readRanges(file, batch); err != nil {
				return nil, nil, err
			}
		}
		n, _ = file.ReadAt(probe[:], dataStart+int64(cursor))
	} else {
		n, _ = io.ReadFull(r, probe[:])
	}
	if n > 0 {
		return nil, nil, fmt.Errorf("safetensors: trailing data after last tensor at offset %d", cursor)
	}
	return out, meta, nil
}

// LoadFile reads a single .safetensors file. Sharded checkpoints — a
// model.safetensors.index.json plus model-00001-of-000NN.safetensors pieces,
// which is how Hugging Face ships every checkpoint above its ~5 GB shard
// limit — go through [LoadSharded] instead; LoadFile deliberately does not
// sniff for an index (explicitness over magic).
func LoadFile(path string) (map[string]*tensor.Tensor, map[string]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil {
		return nil, nil, err
	}
	//perfscan:ignore PS3029 one-time load; safetensors reads bulk JSON header, not field-by-field
	return loadFrom(f, fi.Size())
}
