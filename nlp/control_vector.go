package nlp

import (
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// ControlVector steers a model as llama.cpp's control vectors do: after
// layer i (counted from 0) a decoder adds Directions[i] to the residual
// stream of every token. Directions[0] is always nil, because llama.cpp
// never steers the first layer, and a nil entry adds nothing.
type ControlVector struct {
	// Directions holds one vector of the model width per steered layer.
	Directions [][]float32
}

// ReadControlVectorGGUF reads a llama.cpp control vector file, whose F32
// 1-D tensors direction.N steer layer N (N ≥ 1), scaled by strength.
// Directions repeated within the file add up.
func ReadControlVectorGGUF(path string, strength float32) (ControlVector, error) {
	f, err := gguf.ReadFile(path)
	if err != nil {
		return ControlVector{}, err
	}
	return ControlVectorFromGGUF(f.Tensors, strength)
}

// ControlVectorFromGGUF builds a control vector from the tensors of a
// control vector GGUF, as read by gguf.ReadFile, scaled by strength.
func ControlVectorFromGGUF(tensors map[string]*tensor.Tensor, strength float32) (ControlVector, error) {
	var c ControlVector
	width := -1
	for _, name := range slices.Sorted(maps.Keys(tensors)) {
		index, ok := strings.CutPrefix(name, "direction.")
		layer, err := strconv.Atoi(index)
		if !ok || err != nil || layer < 0 {
			return ControlVector{}, fmt.Errorf("nlp: control vector tensor %q is not direction.N", name)
		}
		if layer == 0 {
			return ControlVector{}, fmt.Errorf("nlp: control vector tensor direction.0 is invalid; layers count from 1")
		}
		t := tensors[name]
		if t.Dtype() != tensor.F32 || len(t.Shape()) != 1 {
			return ControlVector{}, fmt.Errorf("nlp: control vector tensor %s must be 1-D F32", name)
		}
		values := t.Storage().F32()
		if width < 0 {
			width = len(values)
		} else if len(values) != width {
			return ControlVector{}, fmt.Errorf("nlp: control vector tensor %s has %d values, others have %d", name, len(values), width)
		}
		if layer >= len(c.Directions) {
			c.Directions = append(c.Directions, make([][]float32, layer+1-len(c.Directions))...)
		}
		if c.Directions[layer] == nil {
			c.Directions[layer] = make([]float32, width)
		}
		for i, v := range values {
			c.Directions[layer][i] += strength * v
		}
	}
	if width < 0 {
		return ControlVector{}, fmt.Errorf("nlp: control vector has no direction tensors")
	}
	return c, nil
}

// Width is the model width of the vector's directions, or 0 when it has none.
func (c ControlVector) Width() int {
	for _, d := range c.Directions {
		if d != nil {
			return len(d)
		}
	}
	return 0
}

// Add sums other into c, as llama.cpp combines several --control-vector
// files.
func (c *ControlVector) Add(other ControlVector) error {
	if w, o := c.Width(), other.Width(); w != 0 && o != 0 && w != o {
		return fmt.Errorf("nlp: control vectors of width %d and %d cannot be added", w, o)
	}
	for layer, dir := range other.Directions {
		if dir == nil {
			continue
		}
		if layer >= len(c.Directions) {
			c.Directions = append(c.Directions, make([][]float32, layer+1-len(c.Directions))...)
		}
		if c.Directions[layer] == nil {
			c.Directions[layer] = make([]float32, len(dir))
		}
		for i, v := range dir {
			c.Directions[layer][i] += v
		}
	}
	return nil
}

// Range keeps the directions of layers first through last, inclusive, as
// llama.cpp's --control-vector-layer-range; the result shares no memory
// with c.
func (c ControlVector) Range(first, last int) ControlVector {
	out := ControlVector{Directions: make([][]float32, len(c.Directions))}
	for layer, dir := range c.Directions {
		if layer >= first && layer <= last && dir != nil {
			out.Directions[layer] = slices.Clone(dir)
		}
	}
	return out
}
