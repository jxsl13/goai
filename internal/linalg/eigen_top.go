package linalg

import "github.com/jxsl13/goai/internal/parallel"

type rotation struct{ cos, sin float64 }

// A QL sweep rotates adjacent columns starting at high and moving down.
// Only one column index per sweep is needed.
type sweep struct{ high, offset int }
type rotationLog struct {
	pairs  []rotation
	sweeps []sweep
	full   bool
}

// SymEigTop returns the k largest eigenpairs, with 1 <= k <= len(a).
// The QL iteration computes the same eigenvalues as SymEig. Recording its
// rotations lets us reconstruct only the requested columns of Q instead
// of rotating the complete matrix at every step.
func SymEigTop(a [][]float64, k int) ([]float64, [][]float64) {
	n := len(a)
	if k*2 > n || n < 48 {
		v, q := SymEig(a)
		clear(q[k:])
		return v[:k:k], q[:k:k]
	}
	z := make([]float64, n*n)
	for i, row := range a {
		copy(z[i*n:(i+1)*n], row)
	}
	d, e, h := make([]float64, n), make([]float64, n), make([]float64, n)
	first := tridiagonalize(z, n, h, e)
	for i := range d {
		d[i] = z[i*n+i]
	}
	// Bound storage even if the implicit shifts converge slowly.
	tape := rotationLog{pairs: make([]rotation, 0, rotationBudget(e)), sweeps: make([]sweep, 0, 3*n)}
	tql2(nil, n, d, e, &tape, nil)
	if tape.full {
		v, q := SymEig(a)
		clear(q[k:])
		return v[:k:k], q[:k:k]
	}
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	vals := make([]float64, k)
	vecs := make([][]float64, k)
	for i := range k {
		best := i
		for j := i + 1; j < n; j++ {
			if d[order[j]] > d[order[best]] {
				best = j
			}
		}
		order[i], order[best] = order[best], order[i]
		vals[i] = d[order[i]]
	}
	data := make([]float64, n*k)
	work := func(lo, hi int) {
		for col := lo; col < hi; col++ {
			x := data[col*n : (col+1)*n : (col+1)*n]
			x[order[col]] = 1
			// Apply the product of Givens rotations to a coordinate vector.
			end := len(tape.pairs)
			for j := len(tape.sweeps) - 1; j >= 0; j-- {
				s := tape.sweeps[j]
				i := s.high - (end - s.offset) + 1
				for p := end - 1; p >= s.offset; p-- {
					r := tape.pairs[p]
					a, b := x[i], x[i+1]
					x[i], x[i+1] = r.cos*a+r.sin*b, r.cos*b-r.sin*a
					i++
				}
				end = s.offset
			}
			// Q = H_(n-1) ... H_1. Reflect only the leading i entries.
			for i := 1; i < n; i++ {
				if h[i] == 0 {
					continue
				}
				var dot float64
				for j := first[i]; j < i; j++ {
					dot += z[i*n+j] * x[j]
				}
				// A zero reflector coefficient can still change a signed zero.
				for j, v := range z[i*n : i*n+first[i]] {
					if x[j] == 0 {
						x[j] -= dot * v
					}
				}
				for j := first[i]; j < i; j++ {
					x[j] -= dot * z[j*n+i]
				}
			}
			vecs[col] = x
		}
	}
	if n*n*k >= 1<<16 {
		parallel.Rows(k, work)
	} else {
		work(0, k)
	}
	return vals, vecs
}

// Exact zeros split the tridiagonal matrix into independent QL problems.
// Reserve space proportional to the sum of squared block sizes. The
// existing full-solver fallback handles unusually slow convergence.
func rotationBudget(e []float64) int {
	total, start := 0, 0
	for i := 1; i <= len(e); i++ {
		if i == len(e) || e[i] == 0 {
			if width := i - start; width > 1 {
				total += width * width
			}
			start = i
		}
	}
	return total * 3 / 2
}
