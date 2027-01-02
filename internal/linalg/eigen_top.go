package linalg

import (
	"slices"
	"sync"

	"github.com/jxsl13/goai/internal/parallel"
)

type rotation struct{ cos, sin float64 }

// A QL sweep rotates adjacent columns starting at high and moving down.
// Only one column index per sweep is needed.
type sweep struct{ high, offset int }
type rotationLog struct {
	pairs  []rotation
	sweeps []sweep
	full   bool
}

// A top-k solve returns separately allocated vectors. Its overwritten
// input matrix and rotation log are private until all workers finish.
// Retain at most 2 MiB of matrix and 4 MiB of rotations per entry.
type topScratch struct {
	matrix []float64
	pairs  []rotation
}

var topPool sync.Pool

func borrowTop(n int) *topScratch {
	s, _ := topPool.Get().(*topScratch)
	if s == nil {
		s = new(topScratch)
	}
	if cap(s.matrix) < n*n {
		s.matrix = make([]float64, n*n)
	}
	return s
}

func (s *topScratch) release() {
	if cap(s.matrix) > 1<<18 {
		s.matrix = nil
	}
	if cap(s.pairs) > 1<<18 {
		s.pairs = nil
	}
	topPool.Put(s)
}

// SymEigTop returns the k largest eigenpairs, with 1 <= k <= len(a).
// Only the lower triangle is read. Row i may end after entry i.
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
	if n >= 64 {
		input := eigenInput{n: n, rows: a}
		if cuts := input.cuts(); cuts != nil {
			return input.blocks(k, cuts)
		}
	}
	scratch := borrowTop(n)
	defer scratch.release()
	z := scratch.matrix[:n*n]
	for i, row := range a {
		// The upper triangle only holds scaled reflectors. Reduction
		// writes every coefficient read during back-projection.
		dst := z[i*n:][:i+1]
		copied := copy(dst, row)
		clear(dst[copied:])
	}
	d, e, h := make([]float64, n), make([]float64, n), make([]float64, n)
	first := tridiagonalize(z, n, h, e)
	for i := range d {
		d[i] = z[i*n+i]
	}
	// Bound storage even if the implicit shifts converge slowly.
	budget := rotationBudget(e)
	if cap(scratch.pairs) < budget {
		scratch.pairs = make([]rotation, budget)
	}
	tape := rotationLog{pairs: scratch.pairs[:0:budget], sweeps: make([]sweep, 0, 3*n)}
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
	width := 1
	if k >= 4 && len(tape.pairs) >= n*4 {
		width = 4
	}
	// Dense reflectors can act directly on four interleaved vectors.
	// Keep the per-column handling of signed zeros on sparse prefixes.
	densePanel := width == 4 && slices.Max(first) == 0
	work := func(lo, hi int) {
		var panel []float64
		if width == 4 {
			panel = make([]float64, 4*n)
		}
		for tile := lo; tile < hi; tile++ {
			base := tile * width
			limit := min(k, base+width)
			if width == 4 {
				tape.reversePanel(panel, order[base:limit])
				if densePanel {
					for i := 1; i < n; i++ {
						if h[i] != 0 {
							if useEigenPanels {
								basis4(&panel[0], &z[i*n], i, &scaledReflector(z, n, i)[0])
							} else {
								reflectTopFour(panel, z[i*n:][:i], scaledReflector(z, n, i))
							}
						}
					}
				}
			}
			for col := base; col < limit; col++ {
				x := data[col*n : (col+1)*n : (col+1)*n]
				if width == 4 {
					for j := range x {
						x[j] = panel[4*j+col-base]
					}
					if densePanel {
						vecs[col] = x
						continue
					}
				} else {
					x[order[col]] = 1
					tape.reverseColumn(x)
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
					scale := scaledReflector(z, n, i)
					for j := first[i]; j < i; j++ {
						x[j] -= dot * scale[j]
					}
				}
				vecs[col] = x
			}
		}
	}
	tiles := (k + width - 1) / width
	if n*n*k >= 1<<16 {
		parallel.Rows(tiles, work)
	} else {
		work(0, tiles)
	}
	return vals, vecs
}

// Apply the product of Givens rotations to one coordinate vector.
func (t *rotationLog) reverseColumn(x []float64) {
	end := len(t.pairs)
	for j := len(t.sweeps) - 1; j >= 0; j-- {
		s := t.sweeps[j]
		i := s.high - (end - s.offset) + 1
		for p := end - 1; p >= s.offset; p-- {
			r := t.pairs[p]
			a, b := x[i], x[i+1]
			x[i], x[i+1] = r.cos*a+r.sin*b, r.cos*b-r.sin*a
			i++
		}
		end = s.offset
	}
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

// Interleave independent dots without reassociating their sums.
func reflectTopFour(panel, v, scale []float64) {
	var a, b, c, d float64
	for i, t := range v {
		q := panel[i*4:][:4]
		a += q[0] * t
		b += q[1] * t
		c += q[2] * t
		d += q[3] * t
	}
	for i, t := range scale[:len(v)] {
		q := panel[i*4:][:4]
		q[0] -= a * t
		q[1] -= b * t
		q[2] -= c * t
		q[3] -= d * t
	}
}
