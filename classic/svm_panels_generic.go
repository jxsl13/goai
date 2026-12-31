//go:build !arm64 || purego

package classic

const svcVectorRows = false

func svcPanelKernel(dst, query, packed []float64, rbf bool) {
	for i := range dst {
		var sum float64
		for j, v := range query {
			w := packed[(i/8*len(query)+j)*8+i%8]
			if rbf {
				delta := v - w
				sum += delta * delta
			} else {
				sum += v * w
			}
		}
		dst[i] = sum
	}
}

func (m *SVC) linearPrefix(out []float64, x [][]float64) int { return 0 }

func (m *SVC) scorePanels(_, _ []float64) int { return 0 }

func svcSupportProducts(_, _ []float64, _ [][]float64, _ bool) int { return 0 }

func svcPack8(_ []float64, _ [][]float64, _ int)                    { panic("unreachable") }
func (m *SVC) parallelTiles(_ []float64, _ [][]float64, _ int) bool { return false }
