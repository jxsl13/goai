// Package mlx reads checkpoints saved by Apple's MLX framework (mlx-lm and
// mlx-vlm), such as the mlx-community models on Hugging Face.
//
// A checkpoint is a directory with config.json and one or more safetensors
// files. MLX stores each quantized matrix as three tensors: name.weight holds
// packed codes in uint32 words, name.scales and name.biases hold one bfloat16
// scale and bias per group. [Open] supports affine 4-bit groups of 64, the
// format of the common "4bit" checkpoints, and returns those matrices as
// [gguf.MLX4] tensors that goai's quantized layers multiply directly. Stacks
// of matrices, such as the experts of a routed model ([experts, out, in]),
// keep their leading dimensions. A checkpoint may quantize single modules
// differently ("quantization": {"<module>": {"bits": 8, ...}}): such 8-bit
// modules, typically small routers, are decoded to F32, as llama.cpp's
// converter stores them. Other tensors keep their float type.
//
// In plain terms: MLX checkpoints are a common way to share models for
// Macs, and their 4-bit files are smaller than most 4-bit GGUF files. This
// package loads them without Python or MLX itself.
//
// Further reading: the mlx-lm quantization code and the MLX documentation of
// mx.quantize (ml-explore/mlx, ml-explore/mlx-lm), which define the format.
package mlx

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/mlxbank"
	"github.com/jxsl13/goai/tensor"
)

// Checkpoint is an MLX checkpoint read into memory.
type Checkpoint struct {
	// Config is the decoded config.json.
	Config map[string]any
	// Tensors maps tensor names to their data. A quantized matrix appears
	// once, under its name.weight key: 4-bit as an MLX4 tensor of shape
	// [..., out, in] with its scales and biases folded into the blocks,
	// 8-bit decoded to F32.
	Tensors map[string]gguf.QuantTensor
}

// Option configures [Open].
type Option func(*options)

type options struct {
	keep func(string) bool
}

// WithTensorFilter makes [Open] read only the tensors whose name keep
// accepts. For a quantized matrix the name is its name.weight key. Use it to
// skip a vision tower or other parts a caller does not run.
func WithTensorFilter(keep func(name string) bool) Option {
	return func(o *options) { o.keep = keep }
}

const (
	groupSize   = 64
	blockBytes  = 36
	maxHeader   = 100 << 20
	maxElements = 1 << 40
)

type entry struct {
	Dtype   string   `json:"dtype"`
	Shape   []int64  `json:"shape"`
	Offsets [2]int64 `json:"data_offsets"`
}

type located struct {
	file *os.File
	base int64
	size int64
	entry
}

// Open reads the MLX checkpoint in dir. It refuses quantization other than
// affine groups of 64 with 4 bits, or 8 bits for single modules, and tensor
// types other than F32, F16 and BF16, unless a filter passed with
// [WithTensorFilter] skips them.
func Open(dir string, opts ...Option) (*Checkpoint, error) {
	o := options{keep: func(string) bool { return true }}
	for _, opt := range opts {
		opt(&o)
	}
	var cfg map[string]any
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("mlx: %w", err)
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("mlx: config.json: %w", err)
	}
	bits, err := quantization(cfg)
	if err != nil {
		return nil, err
	}

	paths, err := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if err != nil {
		return nil, fmt.Errorf("mlx: %w", err)
	}
	if len(paths) == 0 {
		return nil, fmt.Errorf("mlx: no safetensors files in %s", dir)
	}
	sort.Strings(paths)
	all := map[string]located{}
	for _, p := range paths {
		f, err := os.Open(p)
		if err != nil {
			return nil, fmt.Errorf("mlx: %w", err)
		}
		defer f.Close()
		entries, base, size, err := readHeader(f)
		if err != nil {
			return nil, fmt.Errorf("mlx: %s: %w", filepath.Base(p), err)
		}
		for name, e := range entries {
			if _, dup := all[name]; dup {
				return nil, fmt.Errorf("mlx: tensor %q appears in more than one file", name)
			}
			all[name] = located{f, base, size, e}
		}
	}

	names := make([]string, 0, len(all))
	for name := range all {
		names = append(names, name)
	}
	sort.Strings(names)
	// Filters may hold caller state. Run them serially in name order.
	kept := names[:0]
	for _, name := range names {
		if base, ok := strings.CutSuffix(name, ".scales"); ok {
			if _, ok := all[base+".weight"]; !ok {
				return nil, fmt.Errorf("mlx: %s has no matching %s.weight", name, base)
			}
			continue
		}
		if base, ok := strings.CutSuffix(name, ".biases"); ok {
			if _, ok := all[base+".scales"]; !ok {
				return nil, fmt.Errorf("mlx: %s has no matching %s.scales", name, base)
			}
			continue
		}
		if o.keep(name) {
			kept = append(kept, name)
		}
	}
	tensors, err := readTensors(kept, all, bits)
	if err != nil {
		return nil, err
	}
	return &Checkpoint{Config: cfg, Tensors: tensors}, nil
}

// ReadAt leaves the file position alone, and each tensor owns its output.
// Overlap two reads and their packing work. More readers increase temporary
// storage and slowed large expert checkpoints on M2 Pro.
func readTensors(names []string, all map[string]located, bits map[string]int) (map[string]gguf.QuantTensor, error) {
	type result struct {
		tensor gguf.QuantTensor
		err    error
	}
	results := make([]result, len(names))
	var next atomic.Int64
	read := func() {
		for {
			i := int(next.Add(1) - 1)
			if i >= len(names) {
				return
			}
			results[i].tensor, results[i].err = readTensor(names[i], all, bits)
			if results[i].err != nil {
				// Earlier reads may still be in flight. Stop issuing new work.
				next.Store(int64(len(names)))
				return
			}
		}
	}
	var wg sync.WaitGroup
	if len(names) > 1 && runtime.GOMAXPROCS(0) > 1 {
		wg.Go(read)
	}
	read()
	wg.Wait()
	// Publish only complete tensors and report the first error by name.
	out := make(map[string]gguf.QuantTensor, len(names))
	for i, name := range names {
		if results[i].err != nil {
			return nil, results[i].err
		}
		out[name] = results[i].tensor
	}
	return out, nil
}

func readTensor(name string, all map[string]located, bits map[string]int) (gguf.QuantTensor, error) {
	w := all[name]
	base, ok := strings.CutSuffix(name, ".weight")
	if !ok || w.Dtype != "U32" {
		return readFloat(name, w)
	}
	scales, ok1 := all[base+".scales"]
	biases, ok2 := all[base+".biases"]
	if !ok1 || !ok2 {
		return gguf.QuantTensor{}, fmt.Errorf("mlx: quantized %s lacks scales or biases", name)
	}
	b, ok := bits[base]
	if !ok {
		b = bits[""]
	}
	if b == 0 {
		return gguf.QuantTensor{}, fmt.Errorf("mlx: %s is quantized, but config.json does not quantize it", name)
	}
	return readQuantized(name, w, scales, biases, b)
}

// quantization returns the bits of each quantized module: the default under
// the key "", and per-module overrides under the module path (the tensor name
// without ".weight"); 0 means unquantized. A missing quantization block is a
// float checkpoint. Only affine groups of 64 are accepted, with 4 bits by
// default and 4 or 8 bits for single modules.
func quantization(cfg map[string]any) (map[string]int, error) {
	q, ok := cfg["quantization"].(map[string]any)
	if !ok {
		q, ok = cfg["quantization_config"].(map[string]any)
	}
	if !ok {
		return map[string]int{"": 0}, nil
	}
	check := func(where string, spec map[string]any, allowed ...float64) (int, error) {
		if g, _ := spec["group_size"].(float64); g != groupSize {
			return 0, fmt.Errorf("mlx: quantization%s group_size %v, only %d is supported", where, spec["group_size"], groupSize)
		}
		b, _ := spec["bits"].(float64)
		for _, a := range allowed {
			if b == a {
				if m, ok := spec["mode"]; ok && m != "affine" {
					return 0, fmt.Errorf("mlx: quantization%s mode %v, only affine is supported", where, m)
				}
				return int(b), nil
			}
		}
		return 0, fmt.Errorf("mlx: quantization%s bits %v, supported: %v", where, spec["bits"], allowed)
	}
	def, err := check("", q, 4)
	if err != nil {
		return nil, err
	}
	bits := map[string]int{"": def}
	for key, v := range q {
		switch spec := v.(type) {
		case map[string]any:
			if bits[key], err = check(" of "+key, spec, 4, 8); err != nil {
				return nil, err
			}
		case bool:
			if spec {
				return nil, fmt.Errorf("mlx: quantization of %s is true; give its group_size and bits", key)
			}
			bits[key] = 0
		}
	}
	return bits, nil
}

func readHeader(f *os.File) (map[string]entry, int64, int64, error) {
	st, err := f.Stat()
	if err != nil {
		return nil, 0, 0, err
	}
	var n uint64
	if err := binary.Read(f, binary.LittleEndian, &n); err != nil {
		return nil, 0, 0, fmt.Errorf("header length: %w", err)
	}
	if n > maxHeader || int64(n) > st.Size()-8 {
		return nil, 0, 0, fmt.Errorf("header length %d out of range", n)
	}
	hdr := make([]byte, n)
	if _, err := io.ReadFull(f, hdr); err != nil {
		return nil, 0, 0, fmt.Errorf("header: %w", err)
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(hdr, &raw); err != nil {
		return nil, 0, 0, fmt.Errorf("header: %w", err)
	}
	base := int64(8 + n)
	size := st.Size() - base
	out := make(map[string]entry, len(raw))
	for name, msg := range raw {
		if name == "__metadata__" {
			continue
		}
		var e entry
		if err := json.Unmarshal(msg, &e); err != nil {
			return nil, 0, 0, fmt.Errorf("tensor %q: %w", name, err)
		}
		if e.Offsets[0] < 0 || e.Offsets[1] < e.Offsets[0] || e.Offsets[1] > size {
			return nil, 0, 0, fmt.Errorf("tensor %q data %v outside the %d-byte data section", name, e.Offsets, size)
		}
		out[name] = e
	}
	return out, base, size, nil
}

func (l located) elements() (int64, error) {
	n := int64(1)
	for _, d := range l.Shape {
		if d < 0 || (d > 0 && n > maxElements/d) {
			return 0, fmt.Errorf("shape %v out of range", l.Shape)
		}
		n *= d
	}
	return n, nil
}

func (l located) read(name, dtype string, width int64) ([]byte, error) {
	return l.readWithPrefix(name, dtype, width, 0)
}

// readWithPrefix leaves space for metadata in the final tensor allocation.
func (l located) readWithPrefix(name, dtype string, width, prefix int64) ([]byte, error) {
	if l.Dtype != dtype {
		return nil, fmt.Errorf("mlx: %s has type %s, want %s", name, l.Dtype, dtype)
	}
	n, err := l.elements()
	if err != nil {
		return nil, fmt.Errorf("mlx: %s: %w", name, err)
	}
	if got := l.Offsets[1] - l.Offsets[0]; got != n*width {
		return nil, fmt.Errorf("mlx: %s holds %d bytes, shape %v needs %d", name, got, l.Shape, n*width)
	}
	if n*width > int64(math.MaxInt)-prefix {
		return nil, fmt.Errorf("mlx: %s exceeds addressable memory", name)
	}
	size := int(prefix + n*width)
	var b []byte
	if prefix > 0 && len(l.Shape) == 3 {
		b = mlxbank.Allocate(size)
	} else {
		b = make([]byte, size)
	}
	if _, err := l.file.ReadAt(b[prefix:], l.base+l.Offsets[0]); err != nil {
		return nil, fmt.Errorf("mlx: %s: %w", name, err)
	}
	return b, nil
}

// readQuantized decodes an affine-quantized tensor of shape [..., out, in]:
// 4-bit codes are interleaved with their scales and biases into MLX4 blocks,
// 8-bit codes are decoded to F32.
func readQuantized(name string, w, scales, biases located, bits int) (gguf.QuantTensor, error) {
	dims := len(w.Shape)
	if dims < 2 || len(scales.Shape) != dims || len(biases.Shape) != dims {
		return gguf.QuantTensor{}, fmt.Errorf("mlx: quantized %s must be a matrix or a stack of matrices, got shapes %v, %v, %v", name, w.Shape, scales.Shape, biases.Shape)
	}
	rows := int64(1)
	shape := make(tensor.Shape, dims)
	for i, d := range w.Shape[:dims-1] {
		if d <= 0 || scales.Shape[i] != d || biases.Shape[i] != d || rows > maxElements/d {
			return gguf.QuantTensor{}, fmt.Errorf("mlx: quantized %s shapes %v, %v, %v disagree", name, w.Shape, scales.Shape, biases.Shape)
		}
		rows *= d
		shape[i] = int(d)
	}
	words, groups := w.Shape[dims-1], scales.Shape[dims-1]
	if biases.Shape[dims-1] != groups {
		return gguf.QuantTensor{}, fmt.Errorf("mlx: quantized %s shapes %v, %v, %v disagree", name, w.Shape, scales.Shape, biases.Shape)
	}
	// A group of 64 codes fills 64*bits/32 words: 8 for 4 bits, 16 for 8.
	if groups < 0 || groups > maxElements/int64(2*bits)/rows || words != int64(2*bits)*groups {
		return gguf.QuantTensor{}, fmt.Errorf("mlx: quantized %s has %d code words for %d groups of %d %d-bit codes", name, words, groups, groupSize, bits)
	}
	shape[dims-1] = int(groups * groupSize)
	n := rows * groups
	var prefix int64
	if bits == 4 {
		prefix = 4 * n // two BF16 parameters per group
	}
	data, err := w.readWithPrefix(name, "U32", 4, prefix)
	if err != nil {
		return gguf.QuantTensor{}, err
	}
	s, err := scales.read(name+" scales", "BF16", 2)
	if err != nil {
		return gguf.QuantTensor{}, err
	}
	b, err := biases.read(name+" biases", "BF16", 2)
	if err != nil {
		return gguf.QuantTensor{}, err
	}
	codes := data[prefix:]
	if bits == 8 {
		// Each little-endian word holds four codes, the first in the low byte.
		out := make([]byte, 4*n*groupSize)
		for g := range n {
			scale, bias := bf16(s[2*g:]), bf16(b[2*g:])
			for i, q := range codes[64*g : 64*g+64] {
				binary.LittleEndian.PutUint32(out[4*(64*g+int64(i)):], math.Float32bits(scale*float32(q)+bias))
			}
		}
		return gguf.QuantTensor{Data: out, GGType: uint32(gguf.F32), Shape: shape}, nil
	}
	// Block g ends at 36*(g+1), no later than the next unread code
	// at 4*n + 32*(g+1). The current copy may overlap near the end.
	for g := range n {
		blk := data[g*blockBytes : (g+1)*blockBytes]
		// Bound both sides so the compiler can inline each BF16 copy.
		copy(blk[0:2], s[2*g:2*g+2])
		copy(blk[2:4], b[2*g:2*g+2])
		// Element i of a word sits in bits 4i..4i+3, so the little-endian
		// bytes already hold two elements each, the even one low.
		copy(blk[4:], codes[32*g:32*g+32])
	}
	return gguf.QuantTensor{Data: data, GGType: uint32(gguf.MLX4), Shape: shape}, nil
}

func bf16(p []byte) float32 {
	return math.Float32frombits(uint32(binary.LittleEndian.Uint16(p)) << 16)
}

func readFloat(name string, l located) (gguf.QuantTensor, error) {
	types := map[string]struct {
		qt    gguf.QuantType
		width int64
	}{"F32": {gguf.F32, 4}, "F16": {gguf.F16, 2}, "BF16": {gguf.BF16, 2}}
	ty, ok := types[l.Dtype]
	if !ok {
		return gguf.QuantTensor{}, fmt.Errorf("mlx: %s has unsupported type %s", name, l.Dtype)
	}
	data, err := l.read(name, l.Dtype, ty.width)
	if err != nil {
		return gguf.QuantTensor{}, err
	}
	shape := make(tensor.Shape, len(l.Shape))
	for i, d := range l.Shape {
		if d > math.MaxInt32 {
			return gguf.QuantTensor{}, errors.New("mlx: " + name + " dimension too large")
		}
		shape[i] = int(d)
	}
	return gguf.QuantTensor{Data: data, GGType: uint32(ty.qt), Shape: shape}, nil
}
