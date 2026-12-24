// Package mlx reads checkpoints saved by Apple's MLX framework (mlx-lm and
// mlx-vlm), such as the mlx-community models on Hugging Face.
//
// A checkpoint is a directory with config.json and one or more safetensors
// files. MLX stores each quantized matrix as three tensors: name.weight holds
// packed codes in uint32 words, name.scales and name.biases hold one bfloat16
// scale and bias per group. [Open] supports affine 4-bit groups of 64, the
// format of the common "4bit" checkpoints, and returns those matrices as
// [gguf.MLX4] tensors that goai's quantized layers multiply directly. Other
// tensors keep their float type.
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
	"sort"
	"strings"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// Checkpoint is an MLX checkpoint read into memory.
type Checkpoint struct {
	// Config is the decoded config.json.
	Config map[string]any
	// Tensors maps tensor names to their data. A quantized matrix appears
	// once, under its name.weight key, as an MLX4 tensor of shape [out, in];
	// its scales and biases are folded into the blocks.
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
// affine 4-bit with groups of 64, and tensor types other than F32, F16 and
// BF16, unless a filter passed with [WithTensorFilter] skips them.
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
	if err := checkQuantization(cfg); err != nil {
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

	ck := &Checkpoint{Config: cfg, Tensors: map[string]gguf.QuantTensor{}}
	names := make([]string, 0, len(all))
	for name := range all {
		names = append(names, name)
	}
	sort.Strings(names)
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
		if !o.keep(name) {
			continue
		}
		var t gguf.QuantTensor
		if base, ok := strings.CutSuffix(name, ".weight"); ok && all[name].Dtype == "U32" {
			scales, ok1 := all[base+".scales"]
			biases, ok2 := all[base+".biases"]
			if !ok1 || !ok2 {
				return nil, fmt.Errorf("mlx: quantized %s lacks scales or biases", name)
			}
			t, err = readQuantized(name, all[name], scales, biases)
		} else {
			t, err = readFloat(name, all[name])
		}
		if err != nil {
			return nil, err
		}
		ck.Tensors[name] = t
	}
	return ck, nil
}

// checkQuantization accepts a missing quantization block (a float
// checkpoint) or affine 4-bit groups of 64.
func checkQuantization(cfg map[string]any) error {
	q, ok := cfg["quantization"].(map[string]any)
	if !ok {
		q, ok = cfg["quantization_config"].(map[string]any)
	}
	if !ok {
		return nil
	}
	for key, v := range q {
		switch key {
		case "group_size", "bits", "mode":
		default:
			if _, perLayer := v.(map[string]any); perLayer || v == false {
				return fmt.Errorf("mlx: per-layer quantization (%q) is not supported", key)
			}
		}
	}
	if g, _ := q["group_size"].(float64); g != groupSize {
		return fmt.Errorf("mlx: quantization group_size %v, only %d is supported", q["group_size"], groupSize)
	}
	if b, _ := q["bits"].(float64); b != 4 {
		return fmt.Errorf("mlx: quantization bits %v, only 4 is supported", q["bits"])
	}
	if m, ok := q["mode"]; ok && m != "affine" {
		return fmt.Errorf("mlx: quantization mode %v, only affine is supported", m)
	}
	return nil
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
	b := make([]byte, n*width)
	if _, err := l.file.ReadAt(b, l.base+l.Offsets[0]); err != nil {
		return nil, fmt.Errorf("mlx: %s: %w", name, err)
	}
	return b, nil
}

// readQuantized interleaves codes, scales and biases into MLX4 blocks.
func readQuantized(name string, w, scales, biases located) (gguf.QuantTensor, error) {
	if len(w.Shape) != 2 || len(scales.Shape) != 2 || len(biases.Shape) != 2 {
		return gguf.QuantTensor{}, fmt.Errorf("mlx: quantized %s must be a matrix, got shapes %v, %v, %v", name, w.Shape, scales.Shape, biases.Shape)
	}
	rows, words, groups := w.Shape[0], w.Shape[1], scales.Shape[1]
	if scales.Shape[0] != rows || biases.Shape[0] != rows || biases.Shape[1] != groups {
		return gguf.QuantTensor{}, fmt.Errorf("mlx: quantized %s shapes %v, %v, %v disagree", name, w.Shape, scales.Shape, biases.Shape)
	}
	// Four bits per weight and 64 weights per group mean 8 words per group.
	if words != 8*groups {
		return gguf.QuantTensor{}, fmt.Errorf("mlx: quantized %s has %d code words for %d groups; only 4-bit groups of %d are supported", name, words, groups, groupSize)
	}
	codes, err := w.read(name, "U32", 4)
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
	n := rows * groups
	out := make([]byte, n*blockBytes)
	for g := range n {
		blk := out[g*blockBytes : (g+1)*blockBytes]
		copy(blk[0:2], s[2*g:])
		copy(blk[2:4], b[2*g:])
		// Element i of a word sits in bits 4i..4i+3, so the little-endian
		// bytes already hold two elements each, the even one low.
		copy(blk[4:], codes[32*g:32*g+32])
	}
	return gguf.QuantTensor{Data: out, GGType: uint32(gguf.MLX4), Shape: tensor.Shape{int(rows), int(groups * groupSize)}}, nil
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
