package linalg

import (
	"math"
	"runtime"
	"slices"

	"github.com/jxsl13/goai/internal/parallel"
)

// Recover eigenvectors of an unreduced tridiagonal by factoring
// T-lambda I from both ends. Retain the original reduction for QL
// replay when the spectrum or a residual makes this path unsuitable.
func recoverBasis(z, q, h, e []float64, first []int) bool {
	n := len(h)
	diag := make([]float64, n)
	var scale, spread float64
	for i := range n {
		diag[i] = z[i*n+i]
		spread = max(spread, math.Abs(diag[i]-diag[0]), math.Abs(e[i]))
		scale = max(scale, math.Abs(diag[i]), math.Abs(e[i]))
		if i > 0 && e[i] == 0 {
			return false
		}
	}
	// Closely clustered inputs rarely benefit from independent shifts.
	// Extreme scales leave too little headroom for squared residuals.
	if !(scale > 1e-120 && scale < 1e120 && spread > 1e-5*scale) {
		return false
	}
	values := slices.Clone(diag)
	tql2(nil, n, values, slices.Clone(e), nil, nil)
	// Avoid ill-conditioned shifts and expensive reorthogonalization.
	near := 0
	for i, v := range values {
		for _, w := range values[:i] {
			gap := math.Abs(v - w)
			if gap <= .04*scale {
				near++
			}
			if !(gap > 1e-9*scale) || near > 32*n {
				return false
			}
		}
	}
	parts := min(parallel.Workers(), runtime.GOMAXPROCS(0), n)
	failed := make([]bool, parts)
	parallel.Rows(parts, func(lo, hi int) {
		right := make([]float64, n)
		for c := lo * n / parts; c < hi*n/parts; c++ {
			x := q[c*n:][:n]
			v := values[c]
			twistVector(x, diag, e, v, right)
			if !normalizeTwist(x, diag, e, v, scale) {
				// The diagonal shift may be several ulps from the root.
				// Retry once at the Rayleigh quotient of the candidate.
				var num, den float64
				for i, y := range x {
					num += (diag[i] - v) * y * y
					if i > 0 {
						num += 2 * e[i] * x[i-1] * y
					}
					den += y * y
				}
				twistVector(x, diag, e, v+num/den, right)
				if normalizeTwist(x, diag, e, v, scale) {
					continue
				}
				failed[lo] = true
				return
			}
		}
	})
	if slices.Contains(failed, true) || !checkBasis(q, diag, e, values, scale) {
		clear(q)
		return false
	}
	basisPanels(q, z, h, first, n, true)
	copy(h, values)
	return true
}

// With unit vectors the overlap is at most the sum of residual
// norms divided by the eigenvalue gap. For gaps above 0.04*scale
// the residual limit below gives 1e-12. Explicitly orthogonalize
// nearer pairs and verify the resulting vectors before projection.
func checkBasis(q, d, e, values []float64, scale float64) bool {
	n := len(d)
	for i, v := range values {
		x := q[i*n:][:n]
		changed := false
		for j, w := range values[:i] {
			if math.Abs(v-w) > .04*scale {
				continue
			}
			dot := basisOverlap(x, q[j*n:][:n])
			if !(math.Abs(dot) < 1e-6) {
				return false
			}
			if math.Abs(dot) > 1e-14 {
				changed = true
				for t, y := range q[j*n:][:n] {
					x[t] -= dot * y
				}
			}
		}
		if changed {
			if !normalizeTwist(x, d, e, v, scale) {
				return false
			}
			for j, w := range values[:i] {
				if math.Abs(v-w) > .04*scale {
					continue
				}
				dot := basisOverlap(x, q[j*n:][:n])
				if !(math.Abs(dot) < 1e-12) {
					return false
				}
			}
		}
	}
	return true
}

// Eliminate rows from either end. At each possible joining row the
// remaining scalar is the residual for a unit pivot there. Choose the
// smallest magnitude, then propagate outward along both recurrences.
func twistVector(x, d, e []float64, v float64, right []float64) {
	n := len(x)
	// The two recurrences are independent. Carry both pivots through
	// one pass, using x for the left multipliers until substitution.
	l, r := d[0]-v, d[n-1]-v
	for i := 1; i < n; i++ {
		j := n - i
		a, b := -e[i]/l, -e[j]/r
		x[i-1], right[j] = a, b
		l = d[i] - v + e[i]*a
		r = d[j-1] - v + e[j]*b
	}
	pivot := n - 1
	best := math.Abs(l)
	for i := n - 2; i > 0; i-- {
		t := d[i] - v + e[i+1]*right[i+1]
		residual := math.Abs(t + e[i]*x[i-1])
		if residual < best {
			best, pivot = residual, i
		}
	}
	if math.Abs(r) < best {
		pivot = 0
	}
	x[pivot] = 1
	for i := pivot - 1; i >= 0; i-- {
		x[i] *= x[i+1]
	}
	for i := pivot + 1; i < n; i++ {
		x[i] = right[i] * x[i-1]
	}
}

func normalizeTwist(x, d, e []float64, v, scale float64) bool {
	n := len(x)
	var norm, err float64
	for i, y := range x {
		norm += y * y
		r := (d[i] - v) * y
		if i > 0 {
			r += e[i] * x[i-1]
		}
		if i+1 < n {
			r += e[i+1] * x[i+1]
		}
		err += r * r
	}
	if !(norm < math.Inf(1) && err < norm*(scale*2e-14)*(scale*2e-14)) {
		return false
	}
	inv := 1 / math.Sqrt(norm)
	for i := range x {
		x[i] *= inv
	}
	return true
}

// Independent partial sums shorten the dependency chain for each
// overlap. Both the correction and its verification use this order.
func basisOverlap(x, y []float64) float64 {
	var a, b, c, d float64
	for len(x) >= 4 {
		u, v := (*[4]float64)(x), (*[4]float64)(y)
		a += u[0] * v[0]
		b += u[1] * v[1]
		c += u[2] * v[2]
		d += u[3] * v[3]
		x, y = x[4:], y[4:]
	}
	for i, z := range x {
		a += z * y[i]
	}
	return (a + b) + (c + d)
}
