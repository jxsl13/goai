package linalg

import (
	"math"
	"runtime"
	"slices"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

// SVD computes the reduced singular value decomposition A = U·diag(s)·Vᵀ.
// For an m×n input and p = min(m,n), U is m×p, V is n×p and s contains
// p nonnegative singular values in descending order. The returned f64
// tensors are fresh and the input is unchanged.
//
// Large dense problems use Householder bidiagonalization and shifted QR,
// with a preliminary thin QR for rectangular inputs. Small, structured or
// ill-conditioned inputs use one-sided Jacobi to preserve the relative
// accuracy of small singular values. Neither method forms AᵀA.
func SVD(a *tensor.Tensor) (u, s, v *tensor.Tensor, err error) {
	return decompose(a, true)
}

// Callers that only use singular values can omit both vector matrices
// and every rotation of V. These rotations never feed back into A.
func decompose(a *tensor.Tensor, vectors bool) (u, s, v *tensor.Tensor, err error) {
	f, err := factorSVD(a, vectors)
	if err != nil {
		return nil, nil, nil, err
	}
	m, n := f.m, f.n
	order, sigma, col, vT, wide := f.order, f.sigma, f.col, f.vT, f.wide
	s = tensor.New(tensor.F64, tensor.Shape{n})
	sVec := s.Storage().F64()
	for jj, j := range order {
		sVec[jj] = sigma[j]
	}
	if !vectors {
		return nil, s, nil, nil
	}
	u = tensor.New(tensor.F64, tensor.Shape{m, n})
	v = tensor.New(tensor.F64, tensor.Shape{n, n})
	uMat, vOut := u.Storage().F64(), v.Storage().F64()
	if f.entries != nil {
		// V is a permutation of the identity. Each row of U has
		// at most one nonzero entry, in the corresponding sorted column.
		rank := make([]int, n)
		for jj, j := range order {
			rank[j] = jj
			vOut[j*n+jj] = 1
		}
		for i, e := range f.entries {
			if e.x != 0 && sigma[e.j] > 0 {
				uMat[i*n+rank[e.j]] = e.x / sigma[e.j]
			}
		}
		if wide {
			return v, s, u, nil
		}
		return u, s, v, nil
	}
	if f.qr != nil {
		f.expandLeft(uMat)
	}
	for jj, j := range order {
		if f.qr == nil && sigma[j] > 0 {
			cj := col[j]
			for k := range m {
				//perfscan:ignore PS6011 out-of-range/refactored; SVD decomposition utility
				uMat[k*n+jj] = cj[k] / sigma[j]
			}
		}
		for k := range n {
			vOut[k*n+jj] = vT[j*n+k]
		}
	}

	if wide {
		return v, s, u, nil
	}
	return u, s, v, nil
}

// Keep the rotated columns and permutation until the caller chooses an
// output layout. Pinv consumes columns directly, without forming U and V.
type svdFactors struct {
	entries   []svdEntry // one entry per row for disjoint columns
	m, n      int
	wide      bool
	col       [][]float64
	vT, sigma []float64
	order     []int
	qr        *svdReduction // non-nil when col holds the rotated columns of R
}

func factorSVD(a *tensor.Tensor, vectors bool) (svdFactors, error) {
	m, n, err := shapeMN(a)
	if err != nil {
		return svdFactors{}, err
	}
	short, long := min(m, n), max(m, n)
	// Amortize reduction on large square factors or long columns.
	if short >= 96 || (long >= 256 && short >= 8 && long/short >= 4) {
		x := a
		if m < n {
			x, err = a.Transpose(0, 1)
			if err != nil {
				return svdFactors{}, err
			}
		}
		if denseFirstRow(x, short) {
			if f, ok := reducedSVD(x, long, short, m < n, vectors); ok {
				return f, nil
			}
		}
	}
	return factorJacobi(a, vectors)
}

func factorJacobi(a *tensor.Tensor, vectors bool) (svdFactors, error) {
	m, n, err := shapeMN(a)
	if err != nil {
		return svdFactors{}, err
	}
	wide := m < n
	if wide {
		a, err = a.Transpose(0, 1)
		if err != nil {
			return svdFactors{}, err
		}
		m, n = n, m
	}
	sigma := make([]float64, n)
	if entries, ok := disjointSpectrum(a, m, n, sigma, vectors); ok {
		return svdFactors{m: m, n: n, wide: wide, sigma: sigma, order: singularOrder(sigma), entries: entries}, nil
	}
	var vT []float64
	if vectors {
		vT = make([]float64, n*n)
		for i := range n {
			vT[i*n+i] = 1
		}
	}
	col := toColMajor(a, m, n)
	if groups := jacobiGroups(col); groups == nil {
		jacobiSweeps(col, vT)
	} else if !rotateGroups(col, vT, groups) {
		// A nearly dependent group can produce extremely small columns.
		// Replay the original convergence arithmetic including zero products.
		col = toColMajor(a, m, n)
		if vectors {
			clear(vT)
			for i := range n {
				vT[i*n+i] = 1
			}
		}
		jacobiSweeps(col, vT)
	}
	for j := range n {
		cj := col[j]
		var nrm float64
		for k := range m {
			nrm += cj[k] * cj[k]
		}
		sigma[j] = math.Sqrt(nrm)
	}
	return svdFactors{m: m, n: n, wide: wide, col: col, vT: vT, sigma: sigma, order: singularOrder(sigma)}, nil
}

func singularOrder(sigma []float64) []int {
	n := len(sigma)
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	// slices.SortStableFunc, not sort.SliceStable: the latter reaches its swap through reflection
	// and allocates on every call (PS6009). Same comparator, same stable order.
	//perfscan:ignore PS3002 sorts n singular values (dim-sized); radix precond fails; utility
	slices.SortStableFunc(order, func(a, b int) int {
		switch {
		case sigma[a] > sigma[b]:
			return -1
		case sigma[a] < sigma[b]:
			return 1
		}
		return 0
	})

	return order
}

type svdEntry struct {
	j int
	x float64
}

// One-hot and diagonal inputs already have orthogonal columns. A row
// with two nonzeros disproves this shortcut, usually on the first row.
// Restrict the shortcut to ordinary scales so that products of nonzero
// squared norms are finite and nonzero in the original convergence test.
func disjointSpectrum(a *tensor.Tensor, m, n int, sigma []float64, vectors bool) ([]svdEntry, bool) {
	if n < 4 {
		return nil, false
	}
	st := a.Strides()
	switch a.Dtype() {
	case tensor.F64:
		return disjointColumns(a.Storage().F64()[a.Offset():], m, n, st[0], st[1], sigma, vectors)
	case tensor.F32:
		return disjointColumns(a.Storage().F32()[a.Offset():], m, n, st[0], st[1], sigma, vectors)
	default:
		return nil, false
	}
}

func disjointColumns[T float32 | float64](data []T, m, n, sy, sx int, sigma []float64, vectors bool) ([]svdEntry, bool) {
	var entries []svdEntry
	for i := range m {
		j, x := disjointEntry(data[i*sy:], n, sx)
		if j < 0 {
			return nil, false
		}
		if vectors {
			if i == 0 {
				entries = make([]svdEntry, m)
			}
			entries[i] = svdEntry{j, x}
		}
		sigma[j] += x * x
	}
	for j, v := range sigma {
		if v != 0 && !(v >= 0x1p-500 && v <= 0x1p500) {
			return nil, false
		}
		sigma[j] = math.Sqrt(v)
	}
	return entries, true
}

// A zero row is represented by (0,0). A negative index means the
// row has more than one occupied column. Skip runs of eight zeros in
// contiguous inputs using their bit patterns, without summing values
// that could cancel or underflow.
func disjointEntry[T float32 | float64](data []T, n, sx int) (int, float64) {
	var index int
	var value float64
	j := 0
	if sx == 1 {
		for ; j+8 <= n; j += 8 {
			row := (*[8]T)(data[j:])
			bits := math.Float64bits(float64(row[0])) | math.Float64bits(float64(row[1])) |
				math.Float64bits(float64(row[2])) | math.Float64bits(float64(row[3])) |
				math.Float64bits(float64(row[4])) | math.Float64bits(float64(row[5])) |
				math.Float64bits(float64(row[6])) | math.Float64bits(float64(row[7]))
			if bits == 0 {
				continue
			}
			for k, x := range row {
				if x != 0 {
					if value != 0 {
						return -1, 0
					}
					index, value = j+k, float64(x)
				}
			}
		}
	}
	for ; j < n; j++ {
		x := float64(data[j*sx])
		if x != 0 {
			if value != 0 {
				return -1, 0
			}
			index, value = j, x
		}
	}
	return index, value
}

const jacobiTolerance = 1e-14

// A column participates first as j in (0,j)...(j-1,j), then as i in
// (i,i+1)...(i,n-1). The sum of the two block indices is nondecreasing
// along that sequence. Distinct block pairs with the same sum share no
// columns, so each wave can run concurrently in the original per-column
// order. A barrier separates consecutive waves.
func jacobiSweeps(col [][]float64, vT []float64) {
	n, m := len(col), len(col[0])
	var vectors [][]float64
	if vT != nil {
		vectors = make([][]float64, n)
		for i := range vectors {
			vectors[i] = vT[i*n:][:n]
		}
	}
	var last []int
	if n >= 24 {
		last = make([]int, n)
	}
	work := jacobiSweep{col: col, vectors: vectors, last: last}
	if n < 24 || m*n*n < 1<<18 || runtime.GOMAXPROCS(0) == 1 || parallel.Workers() == 1 {
		for sweep := 0; sweep < 100; sweep++ {
			work.epoch = sweep * n
			if work.block(0, n, 0, n) <= jacobiTolerance {
				return
			}
		}
		return
	}
	tile := max(4, min(24, int(math.Sqrt(32768/float64(m)))))
	blocks := (n + tile - 1) / tile
	maxima := make([]float64, blocks)
	// Rows waits for all readers before the next wave changes these bounds.
	var wave, start int
	run := func(lo, hi int) {
		for k := lo; k < hi; k++ {
			left := start + k
			right := wave - left
			maxima[k] = work.block(left*tile, min(n, (left+1)*tile), right*tile, min(n, (right+1)*tile))
		}
	}
	for sweep := 0; sweep < 100; sweep++ {
		work.epoch = sweep * n
		var off float64
		for wave = 0; wave < 2*blocks-1; wave++ {
			start = max(0, wave-blocks+1)
			count := wave/2 - start + 1
			parallel.Rows(count, run)
			off = max(off, slices.Max(maxima[:count]))
		}
		if off <= jacobiTolerance {
			return
		}
	}
}

type jacobiSweep struct {
	col, vectors [][]float64
	last         []int // last rotation of each column, encoded as epoch + partner
	epoch        int
	guard        bool // signal cancellation when groups are processed separately
}

func (work *jacobiSweep) block(i0, i1, j0, j1 int) float64 {
	col, vectors, last, epoch := work.col, work.vectors, work.last, work.epoch
	n, m := len(col), len(col[0])
	var off float64
	for i := i0; i < i1; i++ {
		for j := max(j0, i+1); j < j1; j++ {
			// Each column sees its partners in ascending order. If neither
			// column has rotated since this pair's previous comparison, the
			// same inner product is still within tolerance. Equality means
			// this pair itself rotated and must be checked again.
			if last != nil && epoch != 0 && last[i] < epoch-n+j && last[j] < epoch-n+i {
				continue
			}
			ci, cj := col[i], col[j] // contiguous columns i,j (streamed by every loop below)
			// These independent sums share one streaming pass. Prior tests
			// that refreshed norms inside the rotation increased SVD_192x192
			// time from 90.4 to 109.3 ms and SVDPCA from 37.6 to 48.7 ms.
			var alpha, beta, gamma float64
			//perfscan:ignore PS3010 SVD fit/analysis utility; callers Pinv/Rank/Cond only, no inference path
			for k := range m {
				alpha += ci[k] * ci[k]
				beta += cj[k] * cj[k]
				gamma += ci[k] * cj[k]
			}
			if alpha == 0 || beta == 0 {
				continue // a zero column can't be rotated meaningfully
			}
			rel := math.Abs(gamma) / math.Sqrt(alpha*beta)
			if rel > off {
				off = rel
			}
			if rel <= jacobiTolerance {
				continue // already orthogonal
			}
			if last != nil {
				last[i], last[j] = epoch+j, epoch+i
			}
			// symmetric Jacobi rotation zeroing the (i,j) inner product; smaller root t=tanθ
			zeta := (beta - alpha) / (2 * gamma)
			var t float64
			if zeta >= 0 {
				t = 1 / (zeta + math.Sqrt(1+zeta*zeta))
			} else {
				t = -1 / (-zeta + math.Sqrt(1+zeta*zeta))
			}
			c := 1 / math.Sqrt(1+t*t)
			sn := c * t
			for k := rotatePairs(ci, cj, c, sn); k < m; k++ {
				ai, aj := ci[k], cj[k]
				ci[k] = c*ai - sn*aj
				cj[k] = sn*ai + c*aj
			}

			if work.guard && (!ordinaryColumn(ci) || !ordinaryColumn(cj)) {
				return math.Inf(1)
			}
			if vectors == nil {
				continue
			}
			vi, vj := vectors[i], vectors[j]
			for k := rotatePairs(vi, vj, c, sn); k < len(vi); k++ {
				a, b := vi[k], vj[k]
				vi[k] = c*a - sn*b
				// Pin the contraction order. Go 1.27/arm64 otherwise fuses sn*a
				// while Go 1.26/arm64 fuses c*b, changing iterative SVD bits.
				vj[k] = svdRotateVSecond(c, b, sn, a)
			}
		}
	}
	return off
}

// Pack a transposed view into one contiguous workspace. A wide input
// already has its original rows in the required order.
func toColMajor(a *tensor.Tensor, m, n int) [][]float64 {
	buf := make([]float64, n*m)
	col := make([][]float64, n)
	for j := range col {
		col[j] = buf[j*m : (j+1)*m : (j+1)*m]
	}
	st := a.Strides()
	switch a.Dtype() {
	case tensor.F64:
		strided.GatherMatrix(buf, a.Storage().F64(), n, m, m, st[1], st[0], a.Offset())
	case tensor.F32:
		strided.GatherMatrix(buf, a.Storage().F32(), n, m, m, st[1], st[0], a.Offset())
	default:
		for j := range n {
			for i := range m {
				col[j][i] = a.AtF64(i, j)
			}
		}
	}
	return col
}
