package mmproj

import (
	"fmt"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// Tensors reads mmproj tensors, keeping matrices in their encoded
// format and recording the first error.
type Tensors struct {
	Raw     *gguf.RawFileHandle
	Weights []*nn.QuantLinear
	Err     error
}

func (w *Tensors) Dense(name string, shape tensor.Shape) *tensor.Tensor {
	if w.Err != nil {
		return nil
	}
	q, ok := w.Raw.Tensors[name]
	if !ok || !q.Shape.Equal(shape) {
		w.Err = fmt.Errorf("mmproj: %s has shape %v, want %v", name, q.Shape, shape)
		return nil
	}
	var t *tensor.Tensor
	t, w.Err = q.Dequantize()
	if w.Err == nil && t.Dtype() != tensor.F32 {
		t = t.Cast(tensor.F32).Contiguous()
	}
	return t
}

// Linear loads an [out, ...] matrix as out rows of the remaining axes.
func (w *Tensors) Linear(name, biasName string, shape tensor.Shape) Linear {
	if w.Err != nil {
		return Linear{}
	}
	q, ok := w.Raw.Tensors[name]
	if !ok || !q.Shape.Equal(shape) {
		w.Err = fmt.Errorf("mmproj: %s has shape %v, want %v", name, q.Shape, shape)
		return Linear{}
	}
	in, out := 1, shape[0]
	for _, n := range shape[1:] {
		in *= n
	}
	q.Shape = tensor.Shape{out, in}
	var weight *nn.QuantLinear
	if pages, off, mapped := w.Raw.MappedTensorPages(name); mapped {
		weight, w.Err = nn.NewMappedQuantLinear(q, pages, off)
	} else if w.Err = q.GatherRowsF32(nil, nil); w.Err == nil {
		weight = &nn.QuantLinear{Weight: q.Data, QT: gguf.QuantType(q.GGType), In: in, Out: out}
	}
	if w.Err != nil {
		return Linear{}
	}
	w.Weights = append(w.Weights, weight)
	var bias *tensor.Tensor
	if biasName != "" {
		bias = w.Dense(biasName, tensor.Shape{out})
	}
	return Linear{name, weight, bias}
}

func (w *Tensors) Norm(prefix string, width int, eps float64) *nn.LayerNorm {
	return &nn.LayerNorm{Gamma: w.Dense(prefix+".weight", tensor.Shape{width}),
		Beta: w.Dense(prefix+".bias", tensor.Shape{width}), Eps: eps}
}
