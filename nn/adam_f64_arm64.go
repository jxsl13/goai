package nn

import (
	"runtime"

	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/tensor"
)

//go:noescape
func adamF64StepNEON(p, grad, m, v *float64, rates *adamF64Coefficients, n int) (done int)

//go:noescape
func adamF32F64StepNEON(p, grad *float32, m, v *float64, rates *adamF64Coefficients, n int) (done int)

func adamF64VectorPrefix(p, g, m, v []float64, rates *adamF64Coefficients) int {
	if len(p) < 64 {
		return 0
	}
	n := len(p) &^ 7
	for i := 0; i < n; {
		size := min(n-i, 4096)
		done := adamF64StepNEON(&p[i], &g[i], &m[i], &v[i], rates, size)
		i += done
		if done != size {
			return i
		}
	}
	return n
}

func adamF32F64VectorPrefix(p, g []float32, m, v []float64, rates *adamF64Coefficients) int {
	if len(p) < 64 {
		return 0
	}
	n := len(p) &^ 7
	for i := 0; i < n; {
		size := min(n-i, 4096)
		done := adamF32F64StepNEON(&p[i], &g[i], &m[i], &v[i], rates, size)
		i += done
		if done != size {
			return i
		}
	}
	return n
}

//go:noescape
func adamMixed64NEON(p, grad, m, v *float64, rates *adamF64Coefficients, n int) (done int)

//go:noescape
func adamMixed32NEON(p, grad *float32, m, v *float64, rates *adamF64Coefficients, n int) (done int)

func adamMixed64Prefix(p, g, m, v []float64, rates *adamF64Coefficients) int {
	if len(p) < 64 {
		return 0
	}
	return adamMixed64NEON(&p[0], &g[0], &m[0], &v[0], rates, len(p)&^7)
}

func adamMixed32Prefix(p, g []float32, m, v []float64, rates *adamF64Coefficients) int {
	if len(p) < 64 {
		return 0
	}
	return adamMixed32NEON(&p[0], &g[0], &m[0], &v[0], rates, len(p)&^7)
}

//go:noescape
func adamBF16Grad32NEON(p *float32, grad *uint16, m, v *float64, rates *adamF64Coefficients, n int) (done int)

//go:noescape
func adamF16Grad32NEON(p *float32, grad *uint16, m, v *float64, rates *adamF64Coefficients, n int) (done int)

//go:noescape
func adamF16PairNEON(p, grad *uint16, m, v *float64, rates *adamF64Coefficients, n int) (done int)

//go:noescape
func adamF16WeightNEON(p *uint16, grad *float32, m, v *float64, rates *adamF64Coefficients, n int) (done int)

//go:noescape
func adamBF16PairNEON(p, grad *uint16, m, v *float64, rates *adamF64Coefficients, n int) (done int)

//go:noescape
func adamBF16WeightNEON(p *uint16, grad *float32, m, v *float64, rates *adamF64Coefficients, n int) (done int)

// Bound long native calls to keep parallel updates responsive. The
// ordinary mixed kernel handles unsupported layouts and partial groups.
func (u mixedUpdate) adamHalfPrefix(p, g *tensor.Tensor, lo, hi int) int {
	n := (hi - lo) &^ 7
	if n < 64 {
		return 0
	}
	for i := 0; i < n; {
		size := min(n-i, 4096)
		done := u.adamHalfBlock(p, g, lo+i, size)
		i += done
		if done != size {
			return i
		}
	}
	return n
}

func (u mixedUpdate) adamHalfBlock(p, g *tensor.Tensor, i, n int) int {
	m, v := &u.m[i], &u.v[i]
	switch p.Dtype() {
	case tensor.F32:
		if g.Dtype() == tensor.BF16 {
			return adamBF16Grad32NEON(&flatF32(p)[i], &flatHalf(g)[i], m, v, u.adam, n)
		}
		if g.Dtype() == tensor.F16 && runtime.GOOS == "darwin" {
			return adamF16Grad32NEON(&flatF32(p)[i], &flatHalf(g)[i], m, v, u.adam, n)
		}
	case tensor.F64:
		if g.Dtype() == tensor.BF16 {
			return adamBF16Grad64NEON(&flatF64(p)[i], &flatHalf(g)[i], m, v, u.adam, n)
		}
	case tensor.F16:
		if runtime.GOOS != "darwin" {
			return 0
		}
		if g.Dtype() == tensor.F16 {
			return adamF16PairNEON(&flatHalf(p)[i], &flatHalf(g)[i], m, v, u.adam, n)
		}
		if g.Dtype() == tensor.F32 {
			return adamF16WeightNEON(&flatHalf(p)[i], &flatF32(g)[i], m, v, u.adam, n)
		}
	case tensor.BF16:
		if !half.NativeBF16() {
			return 0
		}
		if g.Dtype() == tensor.BF16 {
			return adamBF16PairNEON(&flatHalf(p)[i], &flatHalf(g)[i], m, v, u.adam, n)
		}
		if g.Dtype() == tensor.F32 {
			return adamBF16WeightNEON(&flatHalf(p)[i], &flatF32(g)[i], m, v, u.adam, n)
		}
	}
	return 0
}
