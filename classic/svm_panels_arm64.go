//go:build !purego

package classic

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
