//go:build !purego && !race

package classic

const svcMergeWidth = 32
const svcMergeMin = 128

// Keys are read as unsigned by the kernel. A real column is nonnegative,
// so even the largest possible column sorts before both sentinels.
type svcEntry struct {
	col   int
	value float64
}

// Keep a fixed stride for eight independent training row cursors.
// Each training row has one sentinel. The smaller query sentinel is
// consumed instead when both rows are exhausted.
type svcMerge struct {
	data   []svcEntry
	stride int
}

func newSVCMerge(x *CSR) svcMerge {
	n := len(x.RowPtr) - 1
	if n < 16 {
		return svcMerge{}
	}
	width := 0
	for i, end := range x.RowPtr[1:] {
		width = max(width, end-x.RowPtr[i])
	}
	if width == 0 || width > svcMergeWidth || n > (1<<20)/(width+1) || n*width > 3*len(x.Values) {
		return svcMerge{}
	}
	p := svcMerge{make([]svcEntry, n*(width+1)), width + 1}
	for i := range n {
		r := x.row(i)
		dst := p.data[i*p.stride:]
		for j, c := range r.cols {
			dst[j] = svcEntry{c, r.vals[j]}
		}
		dst[len(r.cols)].col = -1
	}
	return p
}

// Avoid worker dispatch for short packed columns.
func (p *svcMerge) serial(n int) bool   { return p.stride > 0 && n <= 65536/p.stride }
func (p *svcMerge) useDense(d int) bool { return p.stride > 0 && p.stride-1 <= d/32 }

//go:noescape
func svcMergeDots(dst *float64, train, q *svcEntry, stride, steps, groups int)

func (p *svcMerge) distances(dst []float64, q csrRow, start int) int {
	if p.stride == 0 || len(q.cols) > svcMergeWidth || len(dst) < 8 {
		return 0
	}
	// At most width+len(q) iterations consume one query slot each.
	// Overlapping coordinates consume both slots in one step. Extra
	// steps then add zero without advancing the training sentinel.
	var query [2 * svcMergeWidth]svcEntry
	for j, c := range q.cols {
		query[j] = svcEntry{c, q.vals[j]}
	}
	steps := p.stride - 1 + len(q.cols)
	for i := len(q.cols); i < steps; i++ {
		query[i].col = -2
	}
	n := len(dst) &^ 7
	for i := 0; i < n; i += 1024 {
		svcMergeDots(&dst[i], &p.data[(start+i)*p.stride], &query[0], p.stride, steps, min(n-i, 1024)/8)
	}
	return n
}
