// Package ssm prepares selective scan inputs without converting an entire
// activation matrix just because channel parameters have higher precision.
package ssm

import "github.com/jxsl13/goai/tensor"

// Dense returns contiguous token matrices with one common type. The
// transition and skip are read separately, once per channel. When token
// matrices differ, widen only the FP32 operands.
func Dense(in []*tensor.Tensor) (u, delta, b, c *tensor.Tensor, ok bool) {
	for _, x := range in {
		if x == nil || x.Dtype() != tensor.F32 && x.Dtype() != tensor.F64 {
			return
		}
	}
	u, delta, b, c = in[0], in[1], in[3], in[4]
	if u.Dtype() == tensor.F32 && delta.Dtype() == tensor.F32 && b.Dtype() == tensor.F32 && c.Dtype() == tensor.F32 {
		return u.Contiguous(), delta.Contiguous(), b.Contiguous(), c.Contiguous(), true
	}
	return Wide(u), Wide(delta), Wide(b), Wide(c), true
}

// Wide returns contiguous FP64 storage for a floating-point operand.
func Wide(x *tensor.Tensor) *tensor.Tensor {
	if x.Dtype() == tensor.F64 {
		return x.Contiguous()
	}
	return x.Cast(tensor.F64)
}
