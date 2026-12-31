//go:build !arm64 || purego || race

package linalg

const (
	luSolveGrain      = 4
	luPacked          = false
	luUpdateThreshold = 1 << 17
)

func luRows4(m []float64, n, start, end, i int) {
	for row := i; row < i+4; row++ {
		subtractRows(m[row*n+end:][:n-end], m[start*n+end:], m[row*n+start:], n, 1, end-start)
	}
}

func (f *LU) forwardTiles(_ []float64, _, _, _ int) int { return 0 }

func (f *LU) factorPanel(start, end int, _ []float64) bool {
	return f.panelRows(start, end)
}

func luSwapPrefix(_, _ []float64) int { return 0 }
