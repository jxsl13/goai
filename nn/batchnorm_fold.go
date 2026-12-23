package nn

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/tensor"
)

// FoldBatchNorm merges an inference-mode BatchNorm that follows a convolution
// into the convolution's weights, the usual way to run a trained CNN without a
// separate normalization op:
//
//	scale = gamma / √(variance + eps)
//	w'[f] = w[f] · scale[f]
//	b'[f] = (b[f] − mean[f]) · scale[f] + beta[f]
//
// w is the conv weight [F,C,KH,KW] (any rank whose first axis is F); b is its
// bias [F], or nil for a conv without bias. gamma, beta, mean and variance are
// the BatchNorm's weight, bias, running_mean and running_var, each [F]. The
// result is computed in float64 and returned in w's dtype; the inputs are not
// modified. eps is the BatchNorm's eps (PyTorch default 1e-5).
func FoldBatchNorm(w, b, gamma, beta, mean, variance *tensor.Tensor, eps float64) (*tensor.Tensor, *tensor.Tensor, error) {
	if w.Ndim() < 1 {
		return nil, nil, fmt.Errorf("nn: FoldBatchNorm needs a weight with a leading output axis, got %v", w.Shape())
	}
	f := w.Shape()[0]
	for name, t := range map[string]*tensor.Tensor{"gamma": gamma, "beta": beta, "mean": mean, "variance": variance} {
		if t == nil || t.Ndim() != 1 || t.Shape()[0] != f {
			return nil, nil, fmt.Errorf("nn: FoldBatchNorm %s must be [%d]", name, f)
		}
	}
	if b != nil && (b.Ndim() != 1 || b.Shape()[0] != f) {
		return nil, nil, fmt.Errorf("nn: FoldBatchNorm bias must be [%d], got %v", f, b.Shape())
	}
	per := w.Numel() / f
	wv := f64Values(w)
	g, be, mu, va := f64Values(gamma), f64Values(beta), f64Values(mean), f64Values(variance)
	var bv []float64
	if b != nil {
		bv = f64Values(b)
	}
	foldedW := tensor.New(tensor.F64, w.Shape())
	foldedB := tensor.New(tensor.F64, tensor.Shape{f})
	nw, nb := foldedW.Storage().F64(), foldedB.Storage().F64()
	for i := range f {
		scale := g[i] / math.Sqrt(va[i]+eps)
		for j := range per {
			nw[i*per+j] = wv[i*per+j] * scale
		}
		bias := 0.0
		if bv != nil {
			bias = bv[i]
		}
		nb[i] = (bias-mu[i])*scale + be[i]
	}
	return foldedW.Cast(w.Dtype()), foldedB.Cast(w.Dtype()), nil
}

// f64Values returns t's elements in row-major order as float64.
func f64Values(t *tensor.Tensor) []float64 {
	return t.Cast(tensor.F64).Contiguous().Storage().F64()
}
