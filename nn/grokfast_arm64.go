package nn

import (
	"runtime"

	"github.com/jxsl13/goai/tensor"
)

//go:noescape
func grokfastEMA64(out, grad *float64, state *float64, n int, lambda, alpha, complement float64) (done int)

//go:noescape
func grokfastMA64(out, grad *float64, state *float64, n int, lambda, divisor float64, history *float64) (done int)

//go:noescape
func grokfastEMA32(out, grad *float32, state *float64, n int, lambda, alpha, complement float64) (done int)

//go:noescape
func grokfastMA32(out, grad *float32, state *float64, n int, lambda, divisor float64, history *float32) (done int)

//go:noescape
func grokfastEMA16(out, grad *uint16, state *float64, n int, lambda, alpha, complement float64) (done int)

//go:noescape
func grokfastMA16(out, grad *uint16, state *float64, n int, lambda, divisor float64, history *uint16) (done int)

//go:noescape
func sgdHalfStep(p, grad *uint16, n int, lr float64) (done int)

// Only the steady state can skip the tile buffers. A history slot
// promoted by a previous wider gradient must keep its wider layout.
func (u mixedUpdate) directHalfPrefix(p, g *tensor.Tensor, lo, hi int) int {
	f := u.filter
	n := (hi - lo) &^ 7
	if runtime.GOOS != "darwin" || n < 64 || p.Dtype() != tensor.F16 || g.Dtype() != tensor.F16 {
		return 0
	}
	// The tiled path had lower latency for large parallel updates.
	if lo != 0 || hi != p.Numel() {
		return 0
	}
	dst, src := flatHalf(p)[lo:hi], flatHalf(g)[lo:hi]
	if f == nil {
		if u.sgd != nil && u.m == nil {
			return sgdHalfStep(&dst[0], &src[0], n, u.sgd.LR)
		}
		return 0
	}
	if e := f.ema; e != nil {
		if !e.inited {
			return 0
		}
		return grokfastEMA16(&dst[0], &src[0], &u.m[lo], n, f.lambda, e.Alpha, 1-e.Alpha)
	}
	if !f.evict || !f.amplify || f.slot.Dtype() != tensor.F16 {
		return 0
	}
	return grokfastMA16(&dst[0], &src[0], &u.m[lo], n, f.lambda, f.div, &flatHalf(f.slot)[lo])
}

func grokfastPrefix[T float32 | float64](out, grad []T, state []float64, history []T, f *grokfastUpdate) int {
	n := min(len(out), len(grad), len(state)) &^ 7
	if n < 64 {
		return 0
	}
	if e := f.ema; e != nil {
		if !e.inited {
			return 0
		}
		if dst, ok := any(out).([]float32); ok {
			return grokfastEMA32(&dst[0], &any(grad).([]float32)[0], &state[0], n, f.lambda, e.Alpha, 1-e.Alpha)
		}
		return grokfastEMA64(&any(out).([]float64)[0], &any(grad).([]float64)[0], &state[0], n, f.lambda, e.Alpha, 1-e.Alpha)
	}
	if !f.evict || !f.amplify || len(history) < n {
		return 0
	}
	if dst, ok := any(out).([]float32); ok {
		return grokfastMA32(&dst[0], &any(grad).([]float32)[0], &state[0], n, f.lambda, f.div, &any(history).([]float32)[0])
	}
	return grokfastMA64(&any(out).([]float64)[0], &any(grad).([]float64)[0], &state[0], n, f.lambda, f.div, &any(history).([]float64)[0])
}
