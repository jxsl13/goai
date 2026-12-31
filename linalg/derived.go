package linalg

import (
	"math"
	"runtime"
	"slices"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// f64Eps is machine epsilon for IEEE-754 binary64 (≈2.220446e-16), used for the standard
// numpy-style singular-value cutoffs.
const f64Eps = 2.220446049250313e-16

// Pinv returns the Moore-Penrose pseudoinverse A⁺ of an m×n matrix via the SVD (§R118; Golub & Van
// Loan §5.5.2): with A = U·diag(σ)·Vᵀ, A⁺ = V·diag(σ⁺)·Uᵀ where σ⁺ᵢ = 1/σᵢ for σᵢ > cutoff and 0
// otherwise, cutoff = rcond·σ_max with numpy's default rcond = 1e-15. A⁺ satisfies the four
// Moore-Penrose conditions; for a full-rank tall matrix it is the least-squares left-inverse
// (AᵀA)⁻¹Aᵀ, and A⁺·b is the least-squares/minimum-norm solution. Result is [n×m] f64.
//
//perfscan:ignore PS6004 correctness/invariant check, no wall-clock; Pinv is utility
func Pinv(a *tensor.Tensor) (*tensor.Tensor, error) {
	f, err := factorSVD(a, true)
	if err != nil {
		return nil, err
	}
	rows, cols := a.Shape()[1], a.Shape()[0]
	out := tensor.New(tensor.F64, tensor.Shape{rows, cols})
	data := out.Storage().F64()
	cutoff := 1e-15 * f.sigma[f.order[0]]
	if f.entries != nil {
		// A disjoint column contributes only to its own rows. Keep
		// the normalization and reciprocal in the same order as SVD.
		for i, e := range f.entries {
			sk := f.sigma[e.j]
			if e.x == 0 || sk <= cutoff {
				continue
			}
			pos := e.j*f.m + i
			if f.wide {
				pos = i*f.n + e.j
			}
			data[pos] = (e.x / sk) * (1 / sk)
		}
		return out, nil
	}
	// Normalize in the working columns exactly as SVD does for U.
	// Apply the inverse to the same factor as V in the public orientation.
	active := f.order[:0]
	inv := make([]float64, f.n)
	for _, k := range f.order {
		sk := f.sigma[k]
		if sk <= cutoff {
			continue
		}
		active = append(active, k)
		inv[k] = 1 / sk
		for j, v := range f.col[k] {
			if sk > 0 {
				f.col[k][j] = v / sk
			} else {
				f.col[k][j] = 0
			}
		}
	}
	if len(active) == 0 {
		return out, nil
	}
	if f.qr != nil {
		f.expandInverse(data, active, inv)
		return out, nil
	}
	work := func(lo, hi int) {
		for i := lo; i < hi; i++ {
			row := data[i*cols:][:cols]
			for _, k := range active {
				left, right := f.vT[k*f.n:][:f.n], f.col[k]
				if f.wide {
					left, right = right, left
				}
				scale := left[i] * inv[k]
				if scale == 0 {
					continue
				}
				bidiagAdd(row, right, scale)
			}
		}
	}
	if rows*cols*len(active) >= 1<<17 {
		parallel.Rows(rows, work)
	} else {
		work(0, rows)
	}
	return out, nil
}

// Rank returns the numerical rank of a — the number of singular values greater than the tolerance
// tol = σ_max · max(m,n) · eps (numpy.linalg.matrix_rank's default). §R118.
func Rank(a *tensor.Tensor) (int, error) {
	m, n, err := shapeMN(a)
	if err != nil {
		return 0, err
	}
	_, s, _, err := decompose(a, false)
	if err != nil {
		return 0, err
	}
	tol := s.AtF64(0) * float64(max(m, n)) * f64Eps
	r := 0
	//perfscan:ignore PS1001 Rank AtF64 over min(m,n) values (small); SVD-dominated utility
	for k := range s.Numel() {
		if s.AtF64(k) > tol {
			r++
		}
	}
	return r, nil
}

// Cond returns the 2-norm condition number σ_max/σ_min of a (numpy.linalg.cond); +Inf when a is
// singular (σ_min = 0). §R118.
func Cond(a *tensor.Tensor) (float64, error) {
	_, s, _, err := decompose(a, false)
	if err != nil {
		return 0, err
	}
	smin := s.AtF64(s.Numel() - 1)
	if smin == 0 {
		return math.Inf(1), nil
	}
	return s.AtF64(0) / smin, nil
}

// Norm2 returns the spectral (induced 2-) norm ‖A‖₂ = σ_max, the largest singular value. §R118.
func Norm2(a *tensor.Tensor) (float64, error) {
	_, s, _, err := decompose(a, false)
	if err != nil {
		return 0, err
	}
	return s.AtF64(0), nil
}

// NormFro returns the Frobenius norm ‖A‖_F = √(Σ_ij a_ij²). §R118.
func NormFro(a *tensor.Tensor) (float64, error) {
	m, n, err := shapeMN(a)
	if err != nil {
		return 0, err
	}
	st := a.Strides()
	switch a.Dtype() {
	case tensor.F64:
		return frobenius(a.Storage().F64()[a.Offset():], m, n, st[0], st[1]), nil
	case tensor.F32:
		return frobenius(a.Storage().F32()[a.Offset():], m, n, st[0], st[1]), nil
	}
	var sum float64
	for i := range m {
		for j := range n {
			v := a.AtF64(i, j)
			sum += v * v
		}
	}
	return math.Sqrt(sum), nil
}

// Keep one row-major accumulator so strided views round like the accessor loop.
func frobenius[T float32 | float64](data []T, m, n, sy, sx int) float64 {
	var sum float64
	for i := range m {
		pos := i * sy
		for range n {
			v := float64(data[pos])
			sum += v * v
			pos += sx
		}
	}
	return math.Sqrt(sum)
}

// Norm1 returns the maximum absolute column sum.
func Norm1(a *tensor.Tensor) (float64, error) { return normAbs(a, true) }

// NormInf returns the maximum absolute row sum.
func NormInf(a *tensor.Tensor) (float64, error) { return normAbs(a, false) }

func normAbs(a *tensor.Tensor, columns bool) (float64, error) {
	m, n, err := shapeMN(a)
	if err != nil {
		return 0, err
	}
	sy, sx := a.Strides()[0], a.Strides()[1]
	if columns {
		m, n = n, m
		sy, sx = sx, sy
	}
	switch a.Dtype() {
	case tensor.F64:
		return maxAbsSum(a.Storage().F64()[a.Offset():], m, n, sy, sx), nil
	case tensor.F32:
		return maxAbsSum(a.Storage().F32()[a.Offset():], m, n, sy, sx), nil
	}
	var best float64
	for i := range m {
		var sum float64
		for j := range n {
			if columns {
				sum += math.Abs(a.AtF64(j, i))
			} else {
				sum += math.Abs(a.AtF64(i, j))
			}
		}
		if sum > best {
			best = sum
		}
	}
	return best, nil
}

func maxAbsSum[T float32 | float64](data []T, m, n, sy, sx int) float64 {
	if m*n < 65536 || m < 16 || runtime.GOMAXPROCS(0) == 1 {
		return absSumRange(data, 0, m, n, sy, sx)
	}
	parts := min(runtime.GOMAXPROCS(0), parallel.Workers(), m/8)
	best := make([]float64, parts)
	parallel.Rows(parts, func(lo, hi int) {
		for k := lo; k < hi; k++ {
			best[k] = absSumRange(data, m*k/parts, m*(k+1)/parts, n, sy, sx)
		}
	})
	return slices.Max(best)
}

// Each sum visits its elements in index order. For column sums process
// neighboring columns together to stream contiguous input rows.
func absSumRange[T float32 | float64](data []T, lo, hi, n, sy, sx int) float64 {
	var best float64
	if sy == 1 && sx != 1 {
		var buf [256]float64
		for first := lo; first < hi; first += len(buf) {
			sums := buf[:min(len(buf), hi-first)]
			clear(sums)
			for j := range n {
				row := data[first+j*sx:][:len(sums)]
				for k, v := range row {
					sums[k] += math.Abs(float64(v))
				}
			}
			for _, sum := range sums {
				if sum > best {
					best = sum
				}
			}
		}
		return best
	}
	for i := lo; i < hi; i++ {
		var sum float64
		pos := i * sy
		for range n {
			sum += math.Abs(float64(data[pos]))
			pos += sx
		}
		if sum > best {
			best = sum
		}
	}
	return best
}
