package cpu

import (
	"runtime"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/tokenlogprobs"
	"github.com/jxsl13/goai/tensor"
)

func tokenLogProbsKernel(backward bool) backend.Kernel {
	k := tokenlogprobs.Kernel{Parallel: parallelWork}
	if vexpF32Fast {
		k.Native32 = tokenLogProbsNative32
	}
	return func(ctx *backend.Context, in []*tensor.Tensor, _ backend.Attrs) ([]*tensor.Tensor, error) {
		return k.Run(ctx, in, backward)
	}
}

func init() {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		std.add(backend.OpTokenLogProbs, dt, tokenLogProbsKernel(false))
		std.add(backend.OpTokenLogProbsBackward, dt, tokenLogProbsKernel(true))
	}
}

// In this regime parallelWork assigns a whole number of SIMD vectors
// per worker. Row tiling therefore introduces no new scalar exp tails.
func tokenLogProbsAligned(rows, width int) bool {
	n := rows * width
	workers := runtime.GOMAXPROCS(0)
	return width%8 == 0 && n >= poolDenseMaxWork && n/parWorkPerWorker >= workers && n%(workers*8) == 0
}

// The optional native FP32 build treats vector lanes and scalar tails
// differently. Run its exp and log kernels over the same flat ranges as
// the composite path. The backward pass reuses the result for exponentials.
func tokenLogProbsNative32(dst, src []float32, targets []int, width, stride int, g *tensor.Tensor) {
	nativeTokenRows(dst, src, targets, width, stride, g, nil, nil)
}

// When scoring for a later gradient, saved holds the exponentials and
// sums retains the rounded denominators before vlogF32 overwrites them.
func nativeTokenRows(dst, src []float32, targets []int, width, stride int, g *tensor.Tensor, saved, sums []float32) []tokenlogprobs.Peak[float32] {
	rows := len(targets)
	exps := saved
	if g != nil {
		exps = dst
	}
	peaks := make([]tokenlogprobs.Peak[float32], rows)
	if tokenLogProbsAligned(rows, width) {
		parallelWork(rows, width, func(lo, hi int) {
			var batch tokenlogprobs.GradientBatch[float32]
			var scratch [2048]float32
			for i := lo; i < hi; i++ {
				row := src[i*stride:][:width]
				peak := tokenlogprobs.RowMax(row)
				peaks[i] = peak
				var sum float64
				for off := 0; off < width; off += len(scratch) {
					end := min(off+len(scratch), width)
					buf := scratch[:end-off]
					if exps != nil {
						buf = exps[i*width+off : i*width+end]
					}
					for j, v := range row[off:end] {
						buf[j] = v - peak.Value
					}
					vexpFullF32(buf, buf)
					for _, v := range buf {
						sum += float64(v)
					}
				}
				if g == nil {
					dst[i] = float32(sum)
				} else {
					batch.Add(dst[i*width:(i+1)*width], row, peak, targets[i], float32(g.AtF64(i)), sum)
				}
			}
			batch.Flush()
		})
	} else {
		if exps == nil {
			exps = make([]float32, rows*width)
		}
		parallelWork(rows, width, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				offset := i * width
				row := src[i*stride:][:width]
				peak := tokenlogprobs.RowMax(row)
				peaks[i] = peak
				shifted := exps[offset : offset+width]
				for j, v := range row {
					shifted[j] = v - peak.Value
				}
			}
		})
		parallelWork(len(exps), 1, func(lo, hi int) { vexpFullF32(exps[lo:hi], exps[lo:hi]) })
		parallelWork(rows, width, func(lo, hi int) {
			var batch tokenlogprobs.GradientBatch[float32]
			for i := lo; i < hi; i++ {
				offset := i * width
				row := exps[offset : offset+width]
				var sum float64
				for _, v := range row {
					sum += float64(v)
				}
				if g == nil {
					dst[i] = float32(sum)
				} else {
					batch.Add(row, src[i*stride:][:width], peaks[i], targets[i], float32(g.AtF64(i)), sum)
				}
			}
			batch.Flush()
		})
	}
	if g == nil {
		copy(sums, dst)
		parallelWork(rows, 1, func(lo, hi int) { vlogF32(dst[lo:hi], dst[lo:hi]) })
		for i, id := range targets {
			dst[i] = (src[i*stride+id] - peaks[i].Value) - dst[i]
		}
	}
	return peaks
}
