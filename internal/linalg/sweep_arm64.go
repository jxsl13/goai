//go:build !purego && !race

package linalg

func rotateEight(z []float64, high int, pairs []rotation) {
	rotateStrip(&z[(high+1)*8], 8, &pairs[0], len(pairs))
}

//go:noescape
func rotateStrip(high *float64, stride int, pairs *rotation, count int)

func rankTwoPrefix(row, u, e []float64, a, b float64) int {
	n := len(row) &^ 7
	if n >= 16 {
		rankTwo8(&row[0], &u[0], &e[0], n, a, b)
		return n
	}
	return 0
}

//go:noescape
func rankTwo8(row, u, e *float64, n int, a, b float64)

const basisWidth = 16
const useEigenPanels = true

// Replay four coordinate vectors in parallel. Unused lanes stay
// independent of the requested columns in the final partial panel.
func (t *rotationLog) reversePanel(panel []float64, order []int) {
	clear(panel)
	for col := range order {
		panel[order[col]*4+col] = 1
	}
	end := len(t.pairs)
	for j := len(t.sweeps) - 1; j >= 0; j-- {
		sw := t.sweeps[j]
		count := end - sw.offset
		if count > 0 {
			reverseFour(&panel[(sw.high-count+1)*4], &t.pairs[end-1], count)
		}
		end = sw.offset
	}
}

//go:noescape
func basis16(panel, v *float64, n int, scale *float64)

//go:noescape
func reverseFour(dst *float64, last *rotation, count int)

//go:noescape
func symmetric8(rows, u, e, sums *float64, stride, count int)

//go:noescape
func rankTwo4(rows, u, e *float64, stride, row, width int)

//go:noescape
func basis4(panel, v *float64, n int, scale *float64)

//go:noescape
func projectNext16(panel, v, scale, dots *float64, n int)
