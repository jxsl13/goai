//go:build !purego

package classic

import "github.com/jxsl13/goai/internal/parallel"

const svcVectorRows = true

//go:noescape
func svcDot8(dst, query, panels *float64, groups, width int)

//go:noescape
func svcDistance8(dst, query, panels *float64, groups, width int)

func svcPanelKernel(dst, query, packed []float64, rbf bool) {
	if rbf {
		svcDistance8(&dst[0], &query[0], &packed[0], len(dst)/8, len(query))
	} else {
		svcDot8(&dst[0], &query[0], &packed[0], len(dst)/8, len(query))
	}
}

//go:noescape
func svcLinearPrefix(rows *[]float64, weights, out *float64, n, width int, bias, biasError, weightError, limit, neg, pos float64) int

func (m *SVC) linearPrefix(out []float64, x [][]float64) int {
	p := m.linear
	if len(p.w) < 8 || len(x) == 0 {
		return 0
	}
	return svcLinearPrefix(&x[0], &p.w[0], &out[0], len(x), len(p.w), m.b, p.biasError, p.weightError, svcLinearLimit, m.classNeg, m.classPos)
}

//go:noescape
func svcDistances4(dst *float64, supports *[]float64, packed *float64, groups, width int)

//go:noescape
func svcDots4(dst *float64, supports *[]float64, packed *float64, groups, width int)

//go:noescape
func svcAccumulate4(out, values, weights *float64, groups int)

// Reuse each feature load across four supports. Apply the same kernel
// transform to all groups before accumulating in support order. Return
// the first support still requiring the single-support loop.
func (m *SVC) scorePanels(scores, packed []float64) int {
	var buf [4 * svcQueryBlock]float64
	groups := len(scores) / 8
	values := buf[:4*len(scores)]
	i := 0
	for ; i+4 <= len(m.sv); i += 4 {
		if m.cfg.kernel == SVMKernelRBF {
			svcDistances4(&values[0], &m.sv[i], &packed[0], groups, m.nFeat)
		} else {
			svcDots4(&values[0], &m.sv[i], &packed[0], groups, m.nFeat)
		}
		m.transformKernels(values)
		svcAccumulate4(&scores[0], &values[0], &m.dualCoef[i], groups)
	}
	return i
}

//go:noescape
func svcSupport8(dst, query *float64, rows *[]float64, groups, width int, rbf bool)

func svcSupportProducts(dst, query []float64, rows [][]float64, rbf bool) int {
	n := len(rows) &^ 7
	if n == 0 || len(query) < 2 {
		return 0
	}
	svcSupport8(&dst[0], &query[0], &rows[0], n/8, len(query), rbf)
	return n
}

// The same eight-row transpose is used for Gaussian mixture queries.
func svcPack8(dst []float64, rows [][]float64, d int) {
	gmmPack8(&dst[0], &rows[0], d/2)
	if d%2 != 0 {
		for i, row := range rows {
			dst[8*(d-1)+i] = row[d-1]
		}
	}
}

// For one or two eight-query panels, retain the four-support kernel.
// Compute disjoint runs of tiles, then accumulate in support order.
func (m *SVC) parallelTiles(out []float64, x [][]float64, workers int) bool {
	d := m.nFeat
	groups := (len(x) + 7) / 8
	n := groups * 8
	tiles := len(m.sv) / 4
	stride := n * 4
	if d > svcMaxQueryWidth || n*d+tiles*stride > svcMaxPoolElements {
		return false
	}
	buf := svcPanelBuffer(n*d + tiles*stride)
	packed, values := buf[:n*d], buf[n*d:]
	var q [16][]float64
	copy(q[:], x)
	for j := len(x); j < n; j++ {
		q[j] = x[0]
	}
	svcPack(packed, q[:n], d)
	parallel.Rows(workers, func(lo, hi int) {
		first, last := lo*tiles/workers, hi*tiles/workers
		for i := first; i < last; i++ {
			if m.cfg.kernel == SVMKernelRBF {
				svcDistances4(&values[i*stride], &m.sv[i*4], &packed[0], groups, d)
			} else {
				svcDots4(&values[i*stride], &m.sv[i*4], &packed[0], groups, d)
			}
		}
		m.transformKernels(values[first*stride : last*stride])
	})
	var scores [16]float64
	for i := range n {
		scores[i] = m.b
	}
	for i := range tiles {
		svcAccumulate4(&scores[0], &values[i*stride], &m.dualCoef[i*4], groups)
	}
	for i := tiles * 4; i < len(m.sv); i++ {
		m.kernelBand(values[:n], m.sv[i], q[:n], packed)
		for j, v := range values[:n] {
			scores[j] += m.dualCoef[i] * v
		}
	}
	copy(out, scores[:len(x)])
	releaseSVCBuffer(buf)
	return true
}
