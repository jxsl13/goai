// Package halfattn validates the shared CPU and reference half attention layout.
package halfattn

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// Validate checks packed batches before slicing any head or batch.
func Validate(in []*tensor.Tensor, attrs backend.Attrs, backward bool) (backend.AttnAttrs, error) {
	a, _ := attrs.(backend.AttnAttrs)
	a = a.WithDefaults()
	count := 3
	if backward {
		count++
	}
	if len(in) != count {
		return a, fmt.Errorf("half attention: expected %d inputs", count)
	}
	for _, t := range in {
		if t.Ndim() != 2 || t.Dtype() != in[0].Dtype() {
			return a, fmt.Errorf("half attention: expected matching rank-two operands")
		}
	}
	q, k, v := in[0].Shape(), in[1].Shape(), in[2].Shape()
	if a.Heads <= 0 || a.KVHeads <= 0 || a.Heads%a.KVHeads != 0 || q[1] == 0 || q[1]%a.Heads != 0 || k[1] != q[1]/a.Heads*a.KVHeads || !k.Equal(v) {
		return a, fmt.Errorf("half attention: incompatible heads %d/%d or Q/K/V shapes %v/%v/%v", a.Heads, a.KVHeads, q, k, v)
	}
	if a.Batch <= 0 || q[0]%a.Batch != 0 || k[0]%a.Batch != 0 || q[0] > k[0] {
		return a, fmt.Errorf("half attention: invalid batch %d or sequence lengths %d/%d", a.Batch, q[0], k[0])
	}
	if backward && (q[0] != k[0] || !q.Equal(in[3].Shape())) {
		return a, fmt.Errorf("half attention: backward needs equal sequence lengths and dO matching Q")
	}
	return a, nil
}
