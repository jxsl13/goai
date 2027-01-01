package classic

import (
	"math"
	"runtime"
	"sync/atomic"

	"github.com/jxsl13/goai/internal/parallel"
)

// Bound per-worker scratch and the length of normal-equation sums.
const pressMax = 128

// For the augmented design A=[X,1], AᵀA=LLᵀ gives each leverage
// as ||L⁻¹aᵢ||². Reuse the OLS solve and stream those norms without
// materializing the n by d orthonormal basis. Return nil for QR
// whenever conditioning or a near-unit leverage makes this unsafe.
func pressGram(x [][]float64, y []float64, d int) []float64 {
	n, p := len(x), d+1
	// Subtract a common target offset before forming Aᵀy. Reuse
	// this buffer for the leverages and then the predictions.
	var offset float64
	for _, v := range y {
		offset += v
	}
	offset /= float64(n)
	out := make([]float64, n)
	for i, v := range y {
		out[i] = v - offset
	}
	data, stride := tryDenseGram(x, nil, out)
	if data == nil {
		stride = (d + 2 + 3) &^ 3
		data = make([]float64, (p+1)*stride)
		olsGram(x, out, d, stride, data)
	}
	rows := make([][]float64, p)
	for j := range rows {
		rows[j] = data[j*stride:][:p:p]
	}
	rhs := data[p*stride:][:p]
	beta := make([]float64, p)
	if solveGram(rows, rhs, beta, stride) != nil {
		return nil
	}
	inv := make([]float64, p)
	// Bound the infinity norm of the inverse by forward substitution
	// with absolute values, keeping each row's bound in the spare RHS.
	var norm, inverse float64
	for i, r := range rows {
		rowSum, bound := r[i], 1.0
		for j, v := range r[:i] {
			rowSum += math.Abs(v)
			bound += math.Abs(v) * rhs[j]
		}
		inv[i] = 1 / r[i]
		rhs[i] = bound * inv[i]
		norm = max(norm, rowSum)
		inverse = max(inverse, rhs[i])
		// This is a conservative dispatch threshold, not a rank test.
		// QR decides whether an ill-conditioned design is acceptable.
		if !(norm*inverse < 128) {
			return nil
		}
	}
	// Compact the lower triangle in place for the batched norm kernel.
	for i, r := range rows {
		copy(data[i*p:][:i+1], r[:i+1])
	}
	var invalid atomic.Bool
	band := func(lo, hi int) {
		if !pressBand(out[lo:hi], x[lo:hi], y[lo:hi], data, beta, inv, offset) {
			invalid.Store(true)
		}
	}
	if n*d*d >= 1<<18 && runtime.GOMAXPROCS(0) > 1 {
		parallel.Rows(n, band)
	} else {
		band(0, n)
	}
	if invalid.Load() {
		return nil
	}
	return out
}

func pressBand(out []float64, x [][]float64, y, lower, beta, inv []float64, offset float64) bool {
	p := len(beta)
	d := p - 1
	i := pressLeverages(out, x, lower, inv)
	var z [pressMax + 1]float64
	for ; i < len(x); i++ {
		var h float64
		for j := range p {
			v := 1.0
			if j < d {
				v = x[i][j]
			}
			for k, l := range lower[j*p:][:j] {
				v -= l * z[k]
			}
			z[j] = v * inv[j]
			h += z[j] * z[j]
		}
		out[i] = h
	}
	for i, h := range out {
		// Limit error amplification from division by 1-h to four.
		if !(h < .75) {
			return false
		}
		pred := beta[d]
		for j, v := range x[i] {
			pred += beta[j] * v
		}
		out[i] = y[i] - (y[i]-offset-pred)/(1-h)
		if !(math.Abs(out[i]) < math.Inf(1)) {
			return false
		}
	}
	return true
}
