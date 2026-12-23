package cpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/spatialpad"
	"github.com/jxsl13/goai/tensor"
)

// Optimized 2-D pooling (§T462): the reference kernels walk AtF64 per element;
// these run on contiguous storage with the channel planes parallelized. Window
// iteration order and arithmetic match the reference exactly (max via strict >
// from −Inf; avg accumulates in (ky,kx) order, one multiply by 1/k²), so results
// are bit-identical (§V3, §V11 tol 0). Also serves every other backend's missing
// pool via the §T461 fallback chain.

func poolDimsCPU(x *tensor.Tensor, attrs backend.Attrs) (n, c, h, w, k, s, ho, wo int, err error) {
	if x.Ndim() != 4 {
		return 0, 0, 0, 0, 0, 0, 0, 0, fmt.Errorf("cpu: pool needs x[N,C,H,W], got %v", x.Shape())
	}
	pa, _ := attrs.(backend.PoolAttrs)
	pa = pa.WithDefaults()
	k, s = pa.Kernel, pa.Stride
	n, c, h, w = x.Shape()[0], x.Shape()[1], x.Shape()[2], x.Shape()[3]
	if k < 1 || s < 1 {
		return 0, 0, 0, 0, 0, 0, 0, 0, fmt.Errorf("cpu: pool invalid kernel %d / stride %d", k, s)
	}
	ho, wo = (h-k)/s+1, (w-k)/s+1
	if h < k || w < k || ho < 1 || wo < 1 {
		return 0, 0, 0, 0, 0, 0, 0, 0, fmt.Errorf("cpu: pool window %d exceeds input %dx%d", k, h, w)
	}
	return n, c, h, w, k, s, ho, wo, nil
}

func pool2dAvg[T normFloat](xs, os []T, n, c, h, w, k, s, ho, wo int, inv float64) {
	planes := n * c
	parallelWork(planes, ho*wo*k*k, func(lo, hi int) {
		for pl := lo; pl < hi; pl++ {
			in0 := pl * h * w
			out0 := pl * ho * wo
			for oy := 0; oy < ho; oy++ {
				orow := os[out0+oy*wo : out0+(oy+1)*wo : out0+(oy+1)*wo]
				for ox := 0; ox < wo; ox++ {
					var acc float64
					for ky := 0; ky < k; ky++ {
						base := in0 + (oy*s+ky)*w + ox*s
						wrow := xs[base : base+k : base+k]
						for _, v := range wrow {
							acc += float64(v)
						}
					}
					orow[ox] = T(acc * inv)
				}
			}
		}
	})
}

func maxPool2dKernel(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	a, _ := attrs.(backend.PoolAttrs)
	a = a.WithDefaults()
	x, shape, err := spatialpad.MaxPoolShape(in, a)
	if err != nil {
		return nil, fmt.Errorf("cpu: %w", err)
	}
	out := tensor.NewOn(ctx.Device(), x.Dtype(), shape)
	spatialpad.MaxPoolInto(x, out, a, parallelWork)
	return []*tensor.Tensor{out}, nil
}

func avgPool2dKernel(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 1 {
		return nil, fmt.Errorf("cpu: pool wants 1 input, got %d", len(in))
	}
	x, attrs, err := spatialpad.PoolInput(in[0], attrs, 0)
	if err != nil {
		return nil, fmt.Errorf("cpu: %w", err)
	}
	n, c, h, w, k, s, ho, wo, err := poolDimsCPU(x, attrs)
	if err != nil {
		return nil, err
	}
	xc := x.Contiguous()
	out := tensor.NewOn(ctx.Device(), x.Dtype(), tensor.Shape{n, c, ho, wo})
	inv := 1 / float64(k*k)
	switch x.Dtype() {
	case tensor.F64:
		pool2dAvg(xc.Storage().F64(), out.Storage().F64(), n, c, h, w, k, s, ho, wo, inv)
	case tensor.F32:
		pool2dAvg(xc.Storage().F32(), out.Storage().F32(), n, c, h, w, k, s, ho, wo, inv)
	default:
		return nil, fmt.Errorf("cpu: unsupported dtype %v", x.Dtype())
	}
	return []*tensor.Tensor{out}, nil
}

func init() {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		std.add(backend.OpMaxPool2D, dt, maxPool2dKernel)
		std.add(backend.OpAvgPool2D, dt, avgPool2dKernel)
	}
}
