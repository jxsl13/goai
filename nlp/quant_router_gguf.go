package nlp

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// decodeRouterWeights decodes [experts, dim] weights into an owned, dense
// [dim, experts] matrix. Decode a few experts at a time so the source rows
// fit in cache and the loader does not need a second matrix-sized buffer.
func decodeRouterWeights(router gguf.QuantTensor) (*tensor.Tensor, error) {
	if len(router.Shape) != 2 {
		return nil, fmt.Errorf("router must be a matrix, got shape %v", router.Shape)
	}
	experts, dim := router.Shape[0], router.Shape[1]
	if experts < 0 || dim < 0 || (dim > 0 && experts > math.MaxInt/4/dim) {
		return nil, fmt.Errorf("invalid router shape %v", router.Shape)
	}
	// Validate the encoding before allocating the output. If it cannot be
	// gathered by row (e.g. a block spans rows), decode it as a whole.
	if err := router.GatherRowsF32(nil, nil); err != nil {
		decoded, err := router.Dequantize()
		if err != nil {
			return nil, err
		}
		view, err := decoded.Transpose(0, 1)
		if err != nil {
			return nil, err
		}
		return view.Contiguous(), nil
	}

	out := tensor.New(tensor.F32, tensor.Shape{dim, experts})
	dst := out.Storage().F32()
	var indices [4]int
	buf := make([]float32, min(len(indices), experts)*dim)
	for start := 0; start < experts; start += len(indices) {
		count := min(len(indices), experts-start)
		for i := range count {
			indices[i] = start + i
		}
		if err := router.GatherRowsF32(buf[:count*dim], indices[:count]); err != nil {
			return nil, err
		}
		if count == 4 {
			a, b := buf[:dim], buf[dim:2*dim]
			c, d := buf[2*dim:3*dim], buf[3*dim:4*dim]
			for j := range dim {
				row := dst[j*experts+start:][:4]
				row[0], row[1], row[2], row[3] = a[j], b[j], c[j], d[j]
			}
		} else {
			for i := range count {
				for j, v := range buf[i*dim:][:dim] {
					dst[j*experts+start+i] = v
				}
			}
		}
	}
	return out, nil
}
