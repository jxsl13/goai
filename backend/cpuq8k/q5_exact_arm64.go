//go:build cgo && (darwin || linux)

package cpuq8k

// #include <stdint.h>
// void q5_exact_matvec(const float *x, const uint8_t *weights, float *out, int rows, int blocks);
// void q5_exact_matmat(const float *x, const uint8_t *weights, float *out, int rows, int cols, int blocks, int stride);
import "C"

import (
	"fmt"
	"math"
	"runtime"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// QMatMul accelerates single-row Q5_K using the GGUF CPU reduction order.
func (p provider) QMatMul(x *tensor.Tensor, weight []byte, qt uint32, n, k int) (*tensor.Tensor, error) {
	if x == nil || x.Ndim() != 2 || x.Shape()[0] != 1 {
		return nil, backend.ErrQuantUnsupported
	}
	return p.q5Project(x, weight, qt, n, k)
}

// QMatMulStrictBatch shares Q5_K dequantization across input rows while
// retaining the accumulation order of QMatMul for each result.
func (p provider) QMatMulStrictBatch(x *tensor.Tensor, weight []byte, qt uint32, n, k int) (*tensor.Tensor, error) {
	if x == nil || x.Ndim() != 2 || x.Shape()[0] < 2 || x.Shape()[0] > shortI8MMPrefillRows {
		return nil, backend.ErrQuantUnsupported
	}
	return p.q5Project(x, weight, qt, n, k)
}

func (p provider) q5Project(x *tensor.Tensor, weight []byte, qt uint32, n, k int) (*tensor.Tensor, error) {
	if qt != uint32(gguf.Q5_K) ||
		x.Dtype() != tensor.F32 || x.Device().Kind() != tensor.KindCPU || n == 0 || k == 0 {
		return nil, backend.ErrQuantUnsupported
	}
	if n <= 0 || k <= 0 || k%256 != 0 || x.Shape()[1] != k || n > math.MaxInt32 || k > math.MaxInt32 {
		return nil, fmt.Errorf("cpu-q8k: invalid Q5_K projection dimensions %d by %d", n, k)
	}
	blocks := k / 256
	stride := blocks * 176
	if n > math.MaxInt/stride || len(weight) != n*stride {
		return nil, fmt.Errorf("cpu-q8k: invalid Q5_K projection weight size %d", len(weight))
	}
	x = x.Contiguous()
	rows := x.Shape()[0]
	src := x.Storage().F32()[x.Offset():][:rows*k]
	if rows > 1 {
		for _, v := range src {
			if math.Float32bits(v)&0x7f800000 == 0x7f800000 {
				return nil, backend.ErrQuantUnsupported
			}
		}
	}
	out := tensor.New(tensor.F32, tensor.Shape{rows, n})
	dst := out.Storage().F32()
	workers := min(n, runtime.GOMAXPROCS(0), max(1, n*k/(1<<17)))
	if p.pool != nil && workers > 1 {
		p.pool.parkIdle()
	}
	parallel.Rows(workers, func(lo, hi int) {
		first, end := lo*n/workers, hi*n/workers
		input, packed, output := (*C.float)(&src[0]), (*C.uint8_t)(&weight[first*stride]), (*C.float)(&dst[first])
		if rows == 1 {
			C.q5_exact_matvec(input, packed, output, C.int(end-first), C.int(blocks))
		} else {
			C.q5_exact_matmat(input, packed, output, C.int(rows), C.int(end-first), C.int(blocks), C.int(n))
		}
	})
	return out, nil
}
