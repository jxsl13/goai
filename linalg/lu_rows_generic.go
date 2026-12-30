//go:build !arm64 || purego || race

package linalg

const luSolveGrain = 4

func luRows4(m []float64, n, start, end, i int) {
	for row := i; row < i+4; row++ {
		subtractRows(m[row*n+end:][:n-end], m[start*n+end:], m[row*n+start:], n, 1, end-start)
	}
}
