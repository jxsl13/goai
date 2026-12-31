// Package gguf reads and writes the GGUF model format (ggml/llama.cpp, §T22, §T107,
// §R7): header (magic "GGUF", version 3), metadata KVs, tensor infos, aligned data
// section. Quantized tensors are dequantized to F32 on load, including Q8_0,
// symmetric Q4_0, affine Q4_1, K-quants, i-quants, MXFP4 and NVFP4, plus F16→F32 and
// raw F32/F64. GGUF stores dims innermost-first; shapes are
// reversed into our row-major convention on read. Write serializes a File back
// (tensors as F32), so Read→Write→Read round-trips exactly (§V15). Quantize/Dequantize
// (§T122) also encode supported write formats such as Q8_0/Q4_0/Q4_1 directly, so quantized weights can be produced,
// not just read.
//
// Further reading: the GGUF specification (ggml-org/ggml docs) and the llama.cpp quantization source — the defining references for this format (file formats have no paper, SPEC V16).
//
// In plain terms: GGUF is the file format of the llama.cpp world — weights, tokenizer and metadata in one file, usually with the weights compressed to a few bits each (quantized) so large models fit in ordinary memory.
package gguf

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/tensor"
)

// nativeLittleEndian reports whether the host stores integers little-endian. GGUF's
// data section is little-endian on disk, so on such hosts (every platform GoAI targets)
// the raw F32 bytes already match the in-memory layout of an F32 tensor and decoding is
// one bulk copy rather than a per-element Float32frombits loop (§T907). Big-endian hosts
// fall back to the element-wise path, so the result is identical either way.
var nativeLittleEndian = func() bool {
	var x uint16 = 1
	return *(*byte)(unsafe.Pointer(&x)) == 1
}()

// rawCopyLE bulk-copies verbatim little-endian source bytes into the backing store of a
// numeric destination slice, collapsing a per-element decode into one memmove. elemSize
// is the byte width of one T. Returns false on a big-endian host or an empty slice,
// signalling the caller to fall back to the element-wise decode.
func rawCopyLE[T any](dst []T, src []byte, elemSize int) bool {
	if !nativeLittleEndian || len(dst) == 0 {
		return false
	}
	copy(unsafe.Slice((*byte)(unsafe.Pointer(&dst[0])), len(dst)*elemSize), src)
	return true
}

const magic = 0x46554747 // "GGUF" little-endian

// metadata value types (spec order).
const (
	vtU8 = iota
	vtI8
	vtU16
	vtI16
	vtU32
	vtI32
	vtF32
	vtBool
	vtString
	vtArray
	vtU64
	vtI64
	vtF64
)

// Zero denotes a variable-width metadata type.
var metadataWidths = [...]uint8{
	vtU8: 1, vtI8: 1, vtU16: 2, vtI16: 2, vtU32: 4, vtI32: 4,
	vtF32: 4, vtBool: 1, vtU64: 8, vtI64: 8, vtF64: 8,
}

const maxMetadataString = 1 << 24

// ggml tensor types we support.
const (
	tF32  = 0
	tF16  = 1
	tQ4_0 = 2
	tQ4_1 = 3
	tQ5_0 = 6
	tQ5_1 = 7
	tQ8_0 = 8
	tQ2_K = 10 // k-quant super-block, asymmetric affine 2-bit (§R104)
	tQ3_K = 11 // k-quant super-block, symmetric 3-bit + high-bit plane (§R103)
	tQ4_K = 12 // k-quant super-block, asymmetric affine (§R100)
	tQ5_K = 13 // k-quant super-block, asymmetric affine + high-bit plane (§R102)
	tQ6_K = 14 // k-quant super-block (§R99)
	tBF16 = 30
	tI32  = 26 // integer tables, such as DeepSeek-V4's hash routes
)

// File is a parsed GGUF file: metadata and dequantized tensors.
type File struct {
	Version  uint32                    // GGUF format version
	Metadata map[string]any            // key→value header metadata
	Tensors  map[string]*tensor.Tensor // tensor name→info map
}

type tensorInfo struct {
	name   string
	shape  tensor.Shape // row-major (reversed from file order)
	ggType uint32
	offset uint64
}

type reader struct {
	r      io.Reader // nil when reading mapped
	n      int64     // bytes consumed
	mapped []byte
	// SCRATCH, because the fixed-size arrays these primitives used to declare LOCALLY were
	// heap-allocated on every call: rd.read hands the slice to io.ReadFull, an interface
	// method, so it escapes and the array escapes with it. A header-heavy file paid one
	// allocation per scalar — u32 and u64 alone were 1.34M objects of a 4.0M profile.
	// Hanging the buffers on the reader, which is already on the heap, costs none.
	num  [8]byte
	sbuf []byte
}

func (rd *reader) read(p []byte) error {
	if rd.r == nil {
		n := copy(p, rd.mapped[rd.n:])
		rd.n += int64(n)
		if n == len(p) {
			return nil
		}
		return shortRead(n)
	}
	m, err := io.ReadFull(rd.r, p)
	rd.n += int64(m)
	return err
}

// Match io.ReadFull on the stream path, including an empty partial read.
func shortRead(available int) error {
	if available == 0 {
		return io.EOF
	}
	return io.ErrUnexpectedEOF
}

func (rd *reader) u32() (uint32, error) {
	b := rd.num[:4]
	if err := rd.read(b); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(b), nil
}

func (rd *reader) u64() (uint64, error) {
	b := rd.num[:8]
	if err := rd.read(b); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(b), nil
}

func (rd *reader) str() (string, error) {
	n, err := rd.u64()
	if err != nil {
		return "", err
	}
	if n > maxMetadataString {
		return "", fmt.Errorf("gguf: unreasonable string length %d", n)
	}
	if n > 64<<10 && rd.r != nil {
		return rd.longStreamString(int(n))
	}
	// Read into the reader's own scratch and convert once. The old form allocated the byte
	// slice AND the string; only the string survives the call, so the slice was pure churn.
	if cap(rd.sbuf) < int(n) {
		rd.sbuf = make([]byte, n)
	}
	b := rd.sbuf[:n]
	if err := rd.read(b); err != nil {
		return "", err
	}
	return string(b), nil
}

// value reads one metadata value of type vt. depth bounds array nesting: GGUF
// arrays may themselves hold arrays (element type ARRAY), so a hostile file
// could nest deeply and blow the stack — depth caps that (§V15).
func (rd *reader) value(vt uint32) (any, error) { return rd.valueDepth(vt, 0) }

func (rd *reader) valueDepth(vt uint32, depth int) (any, error) {
	if depth > 64 {
		return nil, fmt.Errorf("gguf: metadata array nesting exceeds cap")
	}
	switch vt {
	case vtU8, vtI8, vtBool:
		b := rd.num[:1] // receiver scratch: a local array escapes into rd.read (§PS3071)
		if err := rd.read(b); err != nil {
			return nil, err
		}
		switch vt {
		case vtBool:
			return b[0] != 0, nil
		case vtI8:
			return int8(b[0]), nil
		}
		return b[0], nil
	case vtU16, vtI16:
		b := rd.num[:2] // receiver scratch, as above
		if err := rd.read(b); err != nil {
			return nil, err
		}
		v := binary.LittleEndian.Uint16(b)
		if vt == vtI16 {
			return int16(v), nil
		}
		return v, nil
	case vtU32:
		return rd.u32()
	case vtI32:
		v, err := rd.u32()
		return int32(v), err
	case vtF32:
		v, err := rd.u32()
		return math.Float32frombits(v), err
	case vtU64:
		return rd.u64()
	case vtI64:
		v, err := rd.u64()
		return int64(v), err
	case vtF64:
		v, err := rd.u64()
		return math.Float64frombits(v), err
	case vtString:
		return rd.str()
	case vtArray:
		et, err := rd.u32()
		if err != nil {
			return nil, err
		}
		n, err := rd.u64()
		if err != nil {
			return nil, err
		}
		if n > 1<<24 {
			return nil, fmt.Errorf("gguf: unreasonable array length %d", n)
		}
		capacity := min(n, 1024)
		if n > capacity && depth < 64 {
			if et == vtString {
				var values []any
				if rd.mapped != nil {
					values, err = rd.mappedStrings(int(n))
				} else {
					values, err = rd.streamStringArray(int(n))
				}
				if err != nil {
					return nil, err
				}
				return values, nil
			}
			if et < uint32(len(metadataWidths)) && metadataWidths[et] != 0 {
				width := int(metadataWidths[et])
				if rd.mapped == nil {
					values, err := rd.streamFixedArray(et, int(n), width)
					if err != nil {
						return nil, err
					}
					return values, nil
				}
				// A fixed-width mapped array can be sized as soon as its bytes are present.
				remaining := len(rd.mapped) - int(rd.n)
				if n > uint64(remaining/width) {
					return nil, shortRead(remaining % width)
				}
				capacity = n
			}
		}
		arr := make([]any, 0, capacity)
		for range n {
			v, err := rd.valueDepth(et, depth+1)
			if err != nil {
				return nil, err
			}
			arr = append(arr, v)
		}
		return arr, nil
	default:
		return nil, fmt.Errorf("gguf: unknown metadata type %d", vt)
	}
}

// mappedStrings validates the entire array before sizing its result. Vocabulary
// and merge tables contain many small strings. Copying groups into Go strings
// keeps metadata valid after unmapping and bounds what retaining one token pins.
func (rd *reader) mappedStrings(count int) ([]any, error) {
	data := rd.mapped[rd.n:]
	var ends []int
	start, pos := 0, 0
	for range count {
		size, err := stringRecordSize(data[pos:])
		if err != nil {
			return nil, err
		}
		next := pos + size
		if next-start > 64<<10 && pos > start {
			ends = append(ends, pos)
			start = pos
		}
		pos = next
	}
	ends = append(ends, pos)
	rd.n += int64(pos)

	values := make([]any, 0, count)
	start = 0
	for _, end := range ends {
		block := string(data[start:end])
		for len(block) > 0 {
			// A mapped file may have been modified before the copy. Validate
			// the bytes we own before slicing them or growing beyond count.
			size, err := stringRecordSize(block)
			if err != nil {
				return nil, err
			}
			if len(values) == count {
				return nil, fmt.Errorf("gguf: string array changed while reading")
			}
			values = append(values, block[8:size])
			block = block[size:]
		}
		start = end
	}
	if len(values) != count {
		return nil, fmt.Errorf("gguf: string array changed while reading")
	}
	return values, nil
}

// stringRecordSize includes the eight-byte length prefix. The same check applies
// to bytes in a mapping and an owned string copied from it.
func stringRecordSize[T ~[]byte | ~string](data T) (int, error) {
	if len(data) < 8 {
		return 0, shortRead(len(data))
	}
	n := binary.LittleEndian.Uint64([]byte(data[:8]))
	if n > maxMetadataString {
		return 0, fmt.Errorf("gguf: unreasonable string length %d", n)
	}
	if n > uint64(len(data)-8) {
		return 0, shortRead(len(data) - 8)
	}
	return 8 + int(n), nil
}

// parsed is the raw result of reading a GGUF header — metadata + tensor infos + the (still
// encoded) data section — shared by Read (which dequantizes each tensor) and ReadRaw (which
// keeps each tensor in its quantized byte form).
type parsed struct {
	version    uint32
	meta       map[string]any
	infos      []tensorInfo
	data       []byte
	dataOffset int64
}

// parse reads the GGUF header, metadata KVs, tensor infos and the aligned data section.
func parse(r io.Reader) (*parsed, error) { return parseSource(r, nil) }

// parseMapped is parse over one immutable view of the complete file. Once the header cursor reaches
// the aligned data section, parsed.data can view the mapping directly instead of allocating and
// copying the model-sized section. The caller owns mapped for the lifetime of the returned parsed.
func parseMapped(mapped []byte) (*parsed, error) {
	return parseSource(nil, mapped)
}

func parseSource(r io.Reader, mapped []byte) (*parsed, error) {
	rd := &reader{r: r, mapped: mapped}
	m, err := rd.u32()
	if err != nil {
		return nil, fmt.Errorf("gguf: read magic: %w", err)
	}
	if m != magic {
		return nil, fmt.Errorf("gguf: bad magic %#x", m)
	}
	version, err := rd.u32()
	if err != nil {
		return nil, err
	}
	if version < 2 || version > 3 {
		return nil, fmt.Errorf("gguf: unsupported version %d", version)
	}
	nTensors, err := rd.u64()
	if err != nil {
		return nil, err
	}
	nKV, err := rd.u64()
	if err != nil {
		return nil, err
	}
	if nTensors > 1<<20 || nKV > 1<<20 {
		return nil, fmt.Errorf("gguf: unreasonable counts (%d tensors, %d kvs)", nTensors, nKV)
	}

	meta := make(map[string]any, nKV)
	for range nKV {
		key, err := rd.str()
		if err != nil {
			return nil, err
		}
		vt, err := rd.u32()
		if err != nil {
			return nil, err
		}
		if meta[key], err = rd.value(vt); err != nil {
			return nil, fmt.Errorf("gguf: metadata %q: %w", key, err)
		}
	}

	infos := make([]tensorInfo, nTensors)
	for i := range infos {
		name, err := rd.str()
		if err != nil {
			return nil, err
		}
		nd, err := rd.u32()
		if err != nil {
			return nil, err
		}
		if nd > 8 {
			return nil, fmt.Errorf("gguf: tensor %q has %d dims", name, nd)
		}
		//perfscan:ignore PS3035 load-time header parse, nd<=8 tiny alloc
		dims := make([]uint64, nd)
		for d := range dims {
			if dims[d], err = rd.u64(); err != nil {
				return nil, err
			}
		}
		// Validate BEFORE building the tensor: hostile dims must error, never
		// panic or wrap (§V15, B28). Cap each dim and the running product so
		// int overflow (2^63 → negative, n·size wrapping to 0) is impossible.
		// The product guard divides BEFORE multiplying: a post-multiply check
		// itself wraps uint64 (dims 2^40 × 2^40 = 2^80 ≡ 0) and would let a
		// hostile header pass the cap with a shape whose Numel lies.
		const maxDim = 1 << 40
		numel := uint64(1)
		for _, dv := range dims {
			if dv > maxDim {
				return nil, fmt.Errorf("gguf: tensor %q dim %d exceeds cap", name, dv)
			}
			if dv != 0 && numel > maxDim/dv {
				return nil, fmt.Errorf("gguf: tensor %q element count exceeds cap", name)
			}
			numel *= dv
		}
		// file order is innermost-first → reverse into row-major
		shape := make(tensor.Shape, nd)
		for d := range dims {
			shape[int(nd)-1-d] = int(dims[d])
		}
		ggType, err := rd.u32()
		if err != nil {
			return nil, err
		}
		if ggType == tMLX4 {
			return nil, fmt.Errorf("gguf: tensor %q declares goai's in-memory MLX4 type, which GGUF files cannot hold", name)
		}
		offset, err := rd.u64()
		if err != nil {
			return nil, err
		}
		infos[i] = tensorInfo{name: name, shape: shape, ggType: ggType, offset: offset}
	}

	// data section starts at the next alignment boundary
	align := int64(32)
	if a, ok := meta["general.alignment"].(uint32); ok && a > 0 {
		align = int64(a)
	}
	if pad := (align - rd.n%align) % align; pad > 0 {
		if err := rd.read(make([]byte, pad)); err != nil {
			return nil, fmt.Errorf("gguf: skip padding: %w", err)
		}
	}
	// The data section is sized from the tensor table rather than grown by io.ReadAll. ReadAll
	// discovers the length by reallocating at about 1.25x, so a large section is allocated several
	// times over and copied on each growth; the table already says exactly how far the last tensor
	// reaches. This needs no Stat and no seekable reader — it is derived from bytes already parsed.
	//
	// A hostile or truncated file is handled BETTER by this form, not worse: io.ReadFull fails with
	// ErrUnexpectedEOF naming the shortfall, where ReadAll would return a short section and leave
	// decodeTensor to report the same file as a per-tensor range error later.
	// maxPresizedSection bounds what a DECLARED size may make this function allocate. A table is
	// untrusted input: without this, a file claiming a petabyte-long tensor turns a parse into an
	// out-of-memory kill, and one claiming an offset near 2^64 overflowed the addition and panicked
	// in makeslice — which is exactly what the hostile-offset test caught on the first draft here.
	// Anything above the bound falls back to discovering the length by reading, which allocates
	// only what the file actually contains and lets decodeTensor report the range error per tensor.
	const maxPresizedSection = 1 << 40 // 1 TiB: larger than any real model, smaller than a DoS
	var need uint64
	for _, ti := range infos {
		sz, err := byteSize(ti.ggType, ti.shape.Numel())
		if err != nil {
			return nil, fmt.Errorf("gguf: tensor %q: %w", ti.name, err)
		}
		if ti.offset > math.MaxUint64-uint64(sz) { // subtraction form: the sum would wrap (§B47)
			need = 0
			break
		}
		if end := ti.offset + uint64(sz); end > need { // offsets are validated per tensor at decode
			need = end
		}
	}
	var data []byte
	if mapped != nil {
		if rd.n < 0 || rd.n > int64(len(mapped)) {
			return nil, fmt.Errorf("gguf: data offset %d beyond mapped file %d", rd.n, len(mapped))
		}
		tail := mapped[rd.n:]
		if need == 0 || need > maxPresizedSection {
			// Keep the streaming parser's hostile-table behavior: expose only bytes that really
			// exist and let the overflow-safe per-tensor range checks reject impossible extents.
			data = tail
		} else if need > uint64(len(tail)) {
			return nil, fmt.Errorf("gguf: read data (%d bytes): %w", need, io.ErrUnexpectedEOF)
		} else {
			data = tail[:need:need]
		}
	} else if need == 0 || need > maxPresizedSection {
		var err error
		if data, err = io.ReadAll(rd.r); err != nil {
			return nil, fmt.Errorf("gguf: read data: %w", err)
		}
	} else {
		data = make([]byte, need)
		if _, err := io.ReadFull(rd.r, data); err != nil {
			return nil, fmt.Errorf("gguf: read data (%d bytes): %w", need, err)
		}
	}

	return &parsed{version: version, meta: meta, infos: infos, data: data, dataOffset: rd.n}, nil
}

// Read parses a GGUF stream, dequantizing every tensor to an F32 tensor (File.Tensors).
func Read(r io.Reader) (*File, error) {
	p, err := parse(r)
	if err != nil {
		return nil, err
	}
	return readParsed(p)
}

func readParsed(p *parsed) (*File, error) {
	out := &File{Version: p.version, Metadata: p.meta, Tensors: make(map[string]*tensor.Tensor, len(p.infos))}
	// Tensor decode/dequant is CPU-bound and independent per tensor — each reads a disjoint,
	// read-only region of p.data and writes its own fresh output tensor, sharing no mutable
	// state — so decode them across a bounded worker pool. A real model carries hundreds of
	// tensors and the host has many cores; the map is populated single-threaded afterward.
	decoded := make([]*tensor.Tensor, len(p.infos))
	errs := make([]error, len(p.infos))
	workers := min(runtime.GOMAXPROCS(0), len(p.infos))
	if workers > 1 {
		var next atomic.Int64
		var wg sync.WaitGroup
		for range workers {
			wg.Go(func() {
				for {
					i := int(next.Add(1)) - 1 // work-steal (tensors vary in size)
					if i >= len(p.infos) {
						return
					}
					decoded[i], errs[i] = decodeTensor(p.infos[i], p.data)
				}
			})
		}
		wg.Wait()
	} else {
		for i := range p.infos {
			decoded[i], errs[i] = decodeTensor(p.infos[i], p.data)
		}
	}
	for i, ti := range p.infos {
		if errs[i] != nil {
			return nil, errs[i]
		}
		out.Tensors[ti.name] = decoded[i]
	}
	return out, nil
}

// QuantTensor is a tensor kept in its ggml block-quantized (or F32/F16/BF16) byte form as read from a
// GGUF file — the memory-efficient representation for running a model quantized, instead of a
// dequantized float tensor (§T150). Dequantize expands it on demand.
type QuantTensor struct {
	Data   []byte       // raw bytes in the ggml block layout for GGType
	GGType uint32       // ggml tensor type code (0=F32, 1=F16, 8=Q8_0, 12=Q4_K, …)
	Shape  tensor.Shape // logical shape (row-major)
}

// Dequantize decodes the tensor to an F32 tensor — the same result Read produces for it.
func (q QuantTensor) Dequantize() (*tensor.Tensor, error) {
	return decodeTensor(tensorInfo{shape: q.Shape, ggType: q.GGType, offset: 0}, q.Data)
}

// RawFile is a GGUF parsed with each tensor kept in its quantized byte form (QuantTensor) rather
// than dequantized — for building models that run quantized (§T150). Metadata is read as in Read.
type RawFile struct {
	Version  uint32                 // GGUF version
	Metadata map[string]any         // metadata KVs (same as Read)
	Tensors  map[string]QuantTensor // name → still-quantized tensor
}

// rawFileOwner is indirect so even an accidental value-copy of RawFileHandle shares one close state
// instead of copying a used sync.Once and risking a second munmap of the same address range.
type rawFileOwner struct {
	parts     []fingerprintPart
	mappings  [][]byte
	closeOnce sync.Once
	closeErr  error
	release   func() error
}

// RawFileHandle owns the resources behind a raw GGUF opened by OpenRaw. It embeds the parsed
// RawFile so Metadata and Tensors remain directly accessible while keeping the existing RawFile
// data structure source-compatible.
type RawFileHandle struct {
	*RawFile
	owner *rawFileOwner
}

// Close releases the file mapping retained by OpenRaw. It is safe to call Close more than once;
// OpenRaw's buffered fallback has nothing to release and Close is a no-op.
//
// Every QuantTensor.Data view obtained from h becomes invalid after Close. Callers must keep h
// open for as long as any tensor bytes are in use and must not call Close concurrently with their
// use. OpenRaw deliberately installs no finalizer: a copied QuantTensor can outlive its handle,
// so garbage collection of the wrapper is not a safe mapping-lifetime boundary.
func (h *RawFileHandle) Close() error {
	if h == nil || h.owner == nil {
		return nil
	}
	h.owner.closeOnce.Do(func() {
		if h.owner.release != nil {
			h.owner.closeErr = h.owner.release()
			h.owner.release = nil
			h.owner.mappings = nil
		}
		h.owner.parts = nil
	})
	return h.owner.closeErr
}

// MappedTensorPages returns the complete read-only file pages covering a tensor
// and the byte offset of its first element in those pages. This lets a device
// share page-aligned mapped memory. The view may include neighboring file bytes.
// Keep the handle open for the entire use of the view. A buffered tensor or a
// range extending past the last complete page returns ok=false.
func (h *RawFileHandle) MappedTensorPages(name string) (pages []byte, offset int, ok bool) {
	if h == nil || h.RawFile == nil || h.owner == nil || len(h.owner.mappings) == 0 {
		return nil, 0, false
	}
	data := h.Tensors[name].Data
	if len(data) == 0 {
		return nil, 0, false
	}
	addr := uintptr(unsafe.Pointer(unsafe.SliceData(data)))
	page := uintptr(os.Getpagesize())
	for _, mapped := range h.owner.mappings {
		base := uintptr(unsafe.Pointer(unsafe.SliceData(mapped)))
		size := uintptr(len(mapped))
		if base%page != 0 || addr < base || addr-base >= size {
			continue
		}
		start := addr - base
		if uintptr(len(data)) > size-start {
			return nil, 0, false
		}
		end := start + uintptr(len(data))
		padding := (page - end%page) % page
		if padding > size-end {
			return nil, 0, false
		}
		begin, limit := start-start%page, end+padding
		return mapped[begin:limit:limit], int(start - begin), true
	}
	return nil, 0, false
}

// ReadRaw parses a GGUF stream KEEPING each tensor quantized (QuantTensor) — the inverse of the
// eager dequantization Read does, so a quantized model can be loaded without ever materializing
// full-precision weights.
//
// Each QuantTensor.Data is a READ-ONLY VIEW into one shared buffer holding the file's data section.
// Writing through it corrupts other tensors, and retaining any tensor retains the whole section;
// a caller that wants an independent tensor must copy the slice. This halves both the time and the
// allocated bytes of a quantized load compared with copying each tensor out.
func ReadRaw(r io.Reader) (*RawFile, error) {
	p, err := parse(r)
	if err != nil {
		return nil, err
	}
	return readRawParsed(p)
}

func readRawParsed(p *parsed) (*RawFile, error) {
	out := &RawFile{Version: p.version, Metadata: p.meta, Tensors: make(map[string]QuantTensor, len(p.infos))}
	for _, ti := range p.infos {
		need, err := byteSize(ti.ggType, ti.shape.Numel())
		if err != nil {
			return nil, fmt.Errorf("gguf: tensor %q: %w", ti.name, err)
		}
		// subtraction form: offset+need would overflow uint64 for hostile offsets (§B47)
		if ti.offset > uint64(len(p.data)) || uint64(need) > uint64(len(p.data))-ti.offset {
			return nil, fmt.Errorf("gguf: tensor %q data [%d,+%d) beyond section %d",
				ti.name, ti.offset, need, len(p.data))
		}
		// Data is a VIEW into the parse buffer, not a copy. Copying it cost a full model-size
		// allocation and memmove on every load — half the time and half the bytes of ReadRaw
		// (1002129 -> 504042 ns/op, 18950344 -> 9513152 B/op on a 64-tensor model).
		//
		// The contract that buys it, stated because callers depend on it: the bytes are READ-ONLY
		// (writing through one tensor corrupts its neighbors, since they share one allocation), and
		// retaining ANY tensor retains the whole section. For the ordinary case — load a model,
		// keep all of it — that is strictly less memory than before, because the copies were on top
		// of the buffer they came from. A caller that keeps one tensor and drops the rest should
		// copy the slice itself.
		raw := p.data[ti.offset : ti.offset+uint64(need) : ti.offset+uint64(need)]
		out.Tensors[ti.name] = QuantTensor{Data: raw, GGType: ti.ggType, Shape: ti.shape}
	}
	return out, nil
}

// OpenRaw opens a GGUF file while keeping every tensor in its encoded ggml block form. On
// supported Unix systems, a regular non-empty file is mapped read-only and QuantTensor.Data
// values are capacity-clamped views into that mapping, avoiding a model-sized heap allocation and
// copy. The mapping remains live until RawFileHandle.Close; every tensor byte view is invalid
// afterward.
//
// Unsupported platforms, special or empty files, and mapping failures transparently use ReadRaw
// through a buffered reader. Close remains valid and is a no-op for that fallback. A caller must
// not truncate the file or call Close while tensor bytes are in use.
func OpenRaw(path string) (*RawFileHandle, error) { return openRawFile(path, LoadAuto) }

// LoadMode controls how OpenRawModel reads checkpoint bytes.
type LoadMode uint8

const (
	// LoadAuto tries a read-only mapping and uses buffered IO when unavailable.
	LoadAuto LoadMode = iota
	// LoadMmap requires a read-only mapping for every file.
	LoadMmap
	// LoadBuffered reads every file into owned memory.
	LoadBuffered
)

// openRawMapped establishes the ownership boundary shared by OpenRaw and its cleanup tests. On
// success the returned RawFileHandle owns release. On failure this function invokes release before
// it returns, so no malformed input can leak a mapping.
func openRawMapped(mapped []byte, release func() error) (*RawFileHandle, error) {
	p, err := parseMapped(mapped)
	if err == nil {
		var out *RawFile
		out, err = readRawParsed(p)
		if err == nil {
			return &RawFileHandle{RawFile: out, owner: &rawFileOwner{release: release, mappings: [][]byte{mapped}, parts: []fingerprintPart{{mapped: mapped, dataOffset: p.dataOffset}}}}, nil
		}
	}
	return nil, errors.Join(err, release())
}

func openRawFile(path string, mode LoadMode) (*RawFileHandle, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	if mode != LoadBuffered {
		if fi, statErr := f.Stat(); statErr == nil && fi.Mode().IsRegular() && fi.Size() > 0 &&
			fi.Size() <= int64(^uint(0)>>1) {
			if mapped, ok := mmapFileReadOnly(f, int(fi.Size())); ok {
				h, err := openRawMapped(mapped, func() error { return munmapFile(mapped) })
				if absolute, pathErr := filepath.Abs(path); err == nil && pathErr == nil {
					h.owner.parts[0].path, h.owner.parts[0].info = absolute, fi
				}
				return h, err
			}
		} else if mode == LoadMmap && statErr != nil {
			return nil, fmt.Errorf("gguf: stat checkpoint %q: %w", path, statErr)
		}
		if mode == LoadMmap {
			return nil, fmt.Errorf("gguf: cannot memory-map checkpoint %q", path)
		}
	}
	parsed, err := parse(bufio.NewReaderSize(f, 1<<20))
	if err != nil {
		return nil, err
	}
	raw, err := readRawParsed(parsed)
	if err != nil {
		return nil, err
	}
	info, statErr := f.Stat()
	absolute, pathErr := filepath.Abs(path)
	handle := &RawFileHandle{RawFile: raw}
	if statErr == nil && pathErr == nil && info.Mode().IsRegular() {
		handle.owner = &rawFileOwner{parts: []fingerprintPart{{path: absolute, info: info, dataOffset: parsed.dataOffset}}}
	}
	return handle, nil
}

// ReadFile parses a .gguf file.
//
// On supported Unix systems, regular non-empty files are mapped read-only for the duration of the
// call. The parser reads the data section in place, then unmaps only after every returned tensor
// owns independent storage. Callers must not truncate the file concurrently while ReadFile is in
// progress; use Read for mutable or streaming sources. Unsupported platforms, special or empty
// files, and mapping failures transparently use a large buffered reader instead.
func ReadFile(path string) (*File, error) { return readFile(path, true) }

// readFile keeps the buffered control available to package benchmarks and tests. Production always
// asks for mmap; unsupported platforms, special files, empty files, and mapping failures fall back
// to the byte-identical streaming path.
func readFile(path string, allowMmap bool) (*File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	if allowMmap {
		if fi, statErr := f.Stat(); statErr == nil && fi.Mode().IsRegular() && fi.Size() > 0 &&
			fi.Size() <= int64(^uint(0)>>1) {
			if mapped, ok := mmapFileReadOnly(f, int(fi.Size())); ok {
				p, parseErr := parseMapped(mapped)
				var out *File
				if parseErr == nil {
					out, parseErr = readParsed(p)
				}
				unmapErr := munmapFile(mapped)
				if parseErr != nil {
					return nil, parseErr
				}
				if unmapErr != nil {
					return nil, fmt.Errorf("gguf: unmap %q: %w", path, unmapErr)
				}
				return out, nil
			}
		}
	}
	return Read(bufio.NewReaderSize(f, 1<<20))
}

// decodeTensor extracts and (if needed) dequantizes one tensor from data.
func decodeTensor(ti tensorInfo, data []byte) (*tensor.Tensor, error) {
	n := ti.shape.Numel()
	need, err := byteSize(ti.ggType, n)
	if err != nil {
		return nil, fmt.Errorf("gguf: tensor %q: %w", ti.name, err)
	}
	// subtraction form: offset+need would overflow uint64 for hostile offsets (§B47)
	if ti.offset > uint64(len(data)) || uint64(need) > uint64(len(data))-ti.offset {
		return nil, fmt.Errorf("gguf: tensor %q data [%d,+%d) beyond section %d",
			ti.name, ti.offset, need, len(data))
	}
	raw := data[ti.offset : ti.offset+uint64(need)]

	switch ti.ggType {
	case tF32:
		t := tensor.New(tensor.F32, ti.shape)
		decodeF32Into(t.Storage().F32(), raw)
		return t, nil
	case tF16:
		return dequantF16(ti.shape, raw), nil
	case tBF16:
		return dequantBF16(ti.shape, raw), nil
	case tI32:
		return decodeI32(ti.shape, raw)
	case tQ8_0:
		return dequantQ8_0(ti.shape, raw)
	case tQ4_0:
		return dequantQ4_0(ti.shape, raw)
	case tQ4_1:
		return dequantQ4_1(ti.shape, raw)
	case tQ5_0, tQ5_1:
		t := tensor.New(tensor.F32, ti.shape)
		dequantQ5Into(t.Storage().F32(), raw, ti.ggType == tQ5_1)
		return t, nil
	case tQ2_K:
		return dequantQ2_K(ti.shape, raw)
	case tQ3_K:
		return dequantQ3_K(ti.shape, raw)
	case tQ4_K:
		return dequantQ4_K(ti.shape, raw)
	case tQ5_K:
		return dequantQ5_K(ti.shape, raw)
	case tQ6_K:
		return dequantQ6_K(ti.shape, raw)
	case tTQ1_0:
		return dequantTQ1_0(ti.shape, raw)
	case tTQ2_0:
		return dequantTQ2_0(ti.shape, raw)
	case tQ1_0:
		return dequantQ1_0(ti.shape, raw)
	case tMLX4:
		return dequantMLX4(ti.shape, raw)
	case tIQ2_XXS:
		return dequantIQ2_XXS(ti.shape, raw)
	case tIQ2_XS:
		return dequantIQ2_XS(ti.shape, raw)
	case tIQ3_XXS:
		return dequantIQ3_XXS(ti.shape, raw)
	case tIQ1_S:
		return dequantIQ1_S(ti.shape, raw)
	case tIQ4_NL:
		return dequantIQ4_NL(ti.shape, raw)
	case tIQ3_S:
		return dequantIQ3_S(ti.shape, raw)
	case tIQ2_S:
		return dequantIQ2_S(ti.shape, raw)
	case tIQ4_XS:
		return dequantIQ4_XS(ti.shape, raw)
	case tIQ1_M:
		return dequantIQ1_M(ti.shape, raw)
	case tMXFP4:
		return dequantMXFP4(ti.shape, raw)
	case tNVFP4:
		return dequantNVFP4(ti.shape, raw)
	default:
		return nil, fmt.Errorf("gguf: tensor %q: unsupported ggml type %d", ti.name, ti.ggType)
	}
}

const blockElems = 32

func byteSize(ggType uint32, n int) (int, error) {
	switch ggType {
	case tF32, tF16, tBF16, tI32:
		size := 2
		if ggType == tF32 || ggType == tI32 {
			size = 4
		}
		if n < 0 || n > math.MaxInt/size {
			return 0, fmt.Errorf("gguf: type %d element count %d overflows the byte size", ggType, n)
		}
		return n * size, nil
	case tQ8_0:
		if n%blockElems != 0 {
			return 0, fmt.Errorf("Q8_0 numel %d not multiple of %d", n, blockElems)
		}
		return n / blockElems * 34, nil // f16 scale + 32 int8
	case tQ4_0:
		if n%blockElems != 0 {
			return 0, fmt.Errorf("Q4_0 numel %d not multiple of %d", n, blockElems)
		}
		return n / blockElems * 18, nil // f16 scale + 16 nibble-bytes
	case tQ4_1:
		if n%blockElems != 0 {
			return 0, fmt.Errorf("Q4_1 numel %d not multiple of %d", n, blockElems)
		}
		return n / blockElems * q41BlockSize, nil // f16 scale + f16 minimum + 16 nibble-bytes
	case tQ5_0, tQ5_1:
		if n%blockElems != 0 {
			return 0, fmt.Errorf("GGUF type %d numel %d not multiple of %d", ggType, n, blockElems)
		}
		size := q50BlockSize
		if ggType == tQ5_1 {
			size = q51BlockSize
		}
		return n / blockElems * size, nil
	case tTQ1_0:
		if n%tq1BlockElems != 0 {
			return 0, fmt.Errorf("TQ1_0 numel %d not multiple of %d", n, tq1BlockElems)
		}
		return n / tq1BlockElems * tq1BlockSize, nil
	case tTQ2_0:
		if n%tq2BlockElems != 0 {
			return 0, fmt.Errorf("TQ2_0 numel %d not multiple of %d", n, tq2BlockElems)
		}
		return n / tq2BlockElems * tq2BlockSize, nil
	case tQ1_0:
		if n%q1BlockElems != 0 {
			return 0, fmt.Errorf("Q1_0 numel %d not multiple of %d", n, q1BlockElems)
		}
		return n / q1BlockElems * q1BlockSize, nil
	case tMLX4:
		if n%mlx4BlockElems != 0 {
			return 0, fmt.Errorf("MLX4 numel %d not multiple of %d", n, mlx4BlockElems)
		}
		return n / mlx4BlockElems * mlx4BlockSize, nil
	case tQ2_K:
		if n%qkK != 0 {
			return 0, fmt.Errorf("Q2_K numel %d not multiple of %d", n, qkK)
		}
		return n / qkK * q2kBlockSize, nil // 256-element super-block
	case tIQ2_XXS:
		if n%qkK != 0 {
			return 0, fmt.Errorf("IQ2_XXS numel %d not multiple of %d", n, qkK)
		}
		return n / qkK * iq2xxsBlockSize, nil // §T554 i-quant super-block
	case tIQ2_XS:
		if n%qkK != 0 {
			return 0, fmt.Errorf("IQ2_XS numel %d not multiple of %d", n, qkK)
		}
		return n / qkK * iq2xsBlockSize, nil // §T554 i-quant super-block
	case tIQ3_XXS:
		if n%qkK != 0 {
			return 0, fmt.Errorf("IQ3_XXS numel %d not multiple of %d", n, qkK)
		}
		return n / qkK * iq3xxsBlockSize, nil // §T554 i-quant super-block
	case tIQ4_NL:
		if n%blockElems != 0 {
			return 0, fmt.Errorf("IQ4_NL numel %d not multiple of %d", n, blockElems)
		}
		return n / blockElems * iq4nlBlockSize, nil // §T554 i-quant block
	case tIQ4_XS:
		if n%qkK != 0 {
			return 0, fmt.Errorf("IQ4_XS numel %d not multiple of %d", n, qkK)
		}
		return n / qkK * iq4xsBlockSize, nil // §T554 i-quant super-block
	case tIQ3_S:
		if n%qkK != 0 {
			return 0, fmt.Errorf("IQ3_S numel %d not multiple of %d", n, qkK)
		}
		return n / qkK * iq3sBlockSize, nil // §T554 i-quant super-block
	case tIQ2_S:
		if n%qkK != 0 {
			return 0, fmt.Errorf("IQ2_S numel %d not multiple of %d", n, qkK)
		}
		return n / qkK * iq2sBlockSize, nil // §T554 i-quant super-block
	case tIQ1_S:
		if n%qkK != 0 {
			return 0, fmt.Errorf("IQ1_S numel %d not multiple of %d", n, qkK)
		}
		return n / qkK * iq1sBlockSize, nil // §T554 i-quant super-block
	case tIQ1_M:
		if n%qkK != 0 {
			return 0, fmt.Errorf("IQ1_M numel %d not multiple of %d", n, qkK)
		}
		return n / qkK * iq1mBlockSize, nil // §T554 i-quant super-block
	case tMXFP4:
		if n%blockElems != 0 {
			return 0, fmt.Errorf("MXFP4 numel %d not multiple of %d", n, blockElems)
		}
		return n / blockElems * mxfp4BlockSize, nil // §T555 microscaling block
	case tNVFP4:
		if n%nvfp4Block != 0 {
			return 0, fmt.Errorf("NVFP4 numel %d not multiple of %d", n, nvfp4Block)
		}
		return n / nvfp4Block * nvfp4BlockSize, nil
	case tQ3_K:
		if n%qkK != 0 {
			return 0, fmt.Errorf("Q3_K numel %d not multiple of %d", n, qkK)
		}
		return n / qkK * q3kBlockSize, nil // 256-element super-block
	case tQ4_K:
		if n%qkK != 0 {
			return 0, fmt.Errorf("Q4_K numel %d not multiple of %d", n, qkK)
		}
		return n / qkK * q4kBlockSize, nil // 256-element super-block
	case tQ5_K:
		if n%qkK != 0 {
			return 0, fmt.Errorf("Q5_K numel %d not multiple of %d", n, qkK)
		}
		return n / qkK * q5kBlockSize, nil // 256-element super-block
	case tQ6_K:
		if n%qkK != 0 {
			return 0, fmt.Errorf("Q6_K numel %d not multiple of %d", n, qkK)
		}
		return n / qkK * q6kBlockSize, nil // 256-element super-block
	default:
		return 0, fmt.Errorf("unsupported ggml type %d", ggType)
	}
}

// dequantQ8_0: per 32-block, x[i] = d · q[i] with d f16 and q int8.
// Fixed-length block subslices let the compiler drop the per-element bounds
// checks in the inner loop (docs/perf-notes-lowlevel.md).
func dequantQ8_0(shape tensor.Shape, raw []byte) (*tensor.Tensor, error) {
	t := tensor.New(tensor.F32, shape)
	dequantQ8_0Into(t.Storage().F32(), raw)
	return t, nil
}

// dequantQ8_0Into is dequantQ8_0 writing into a caller-provided dst — lets QMatMul
// reuse one row buffer across all weight rows. Byte-for-byte the tensor form.
// dequantQ8Into0, when non-nil (amd64+simd), does the Q8_0 dequant with an AVX2
// int8→float kernel (bit-exact: same d·float32(int8(q)) per element). Nil → scalar.
var dequantQ8Into0 func(dst []float32, raw []byte)

func dequantQ8_0Into(dst []float32, raw []byte) {
	if dequantQ8Into0 != nil {
		dequantQ8Into0(dst, raw)
		return
	}
	for b := 0; b*blockElems < len(dst); b++ {
		blk := raw[b*34 : b*34+34]
		d := half.WidenF16(binary.LittleEndian.Uint16(blk))
		y, q := dst[b*blockElems:b*blockElems+blockElems], blk[2:34]
		for i := range y {
			y[i] = d * float32(int8(q[i]))
		}
	}
}

// dequantQ4_0: per 32-block, 16 bytes hold 32 nibbles; x = d·(nibble−8). The
// ggml layout pairs element i with i+16: low nibble → i, high nibble → i+16.
func dequantQ4_0(shape tensor.Shape, raw []byte) (*tensor.Tensor, error) {
	t := tensor.New(tensor.F32, shape)
	dequantQ4_0Into(t.Storage().F32(), raw)
	return t, nil
}

var dequantQ40Native func([]float32, []byte)

// dequantQ4_0Into is dequantQ4_0 writing into a caller-provided dst — lets QMatMul
// reuse one row buffer across all weight rows. Byte-for-byte the tensor form.
func dequantQ4_0Into(dst []float32, raw []byte) {
	if dequantQ40Native != nil && len(dst) > 0 && len(dst)%blockElems == 0 && len(dst)/blockElems <= len(raw)/18 {
		dequantQ40Native(dst, raw)
		return
	}
	dequantQ40Scalar(dst, raw)
}

func dequantQ40Scalar(dst []float32, raw []byte) {
	for b := 0; b*blockElems < len(dst); b++ {
		blk := raw[b*18 : b*18+18]
		d := half.WidenF16(binary.LittleEndian.Uint16(blk))
		y, qs := dst[b*blockElems:b*blockElems+blockElems], blk[2:18]
		for i, q := range qs {
			y[i] = d * float32(int(q&0x0F)-8)
			y[i+16] = d * float32(int(q>>4)-8)
		}
	}
}
