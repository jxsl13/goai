//go:build !purego && !race

package classic

import (
	"fmt"
	"math"
)

//go:noescape
func weightedGramNEON(dst, x *float64, stride, first, last int, w *[4]float64)

func weightedGram4(dst, x []float64, stride, first, last int, w *[4]float64) {
	weightedGramNEON(&dst[0], &x[0], stride, first, last, w)
}

//go:noescape
func gramPanelNEON(dst, x, weights *float64, stride, count, first, last int)

func gramPanel4(dst, x, weights []float64, stride, first, last int) {
	gramPanelNEON(&dst[0], &x[0], &weights[0], stride, len(weights), first, last)
}

//go:noescape
func newtonUpdate4(dst, src, weights *float64, stride, count, width int)

// The Gram workspace has a fixed row stride. Its upper triangle can
// hold the transpose of the completed panels until the next iteration.
// This lets the trailing update read four adjacent coefficients at once.
func solveGram(h [][]float64, b, x []float64, stride int) error {
	n := len(b)
	if n < 48 {
		return cholSolveTo(h, b, h, x)
	}
	const block = 8
	for start := 0; start < n; start += block {
		end := min(n, start+block)
		for j := start; j < end; j++ {
			row := h[j]
			v := row[j]
			for k := start; k < j; k++ {
				v -= row[k] * row[k]
			}
			if v <= 0 {
				return fmt.Errorf("classic: matrix not positive definite (pivot %g at %d)", v, j)
			}
			row[j] = math.Sqrt(v)
			for i := j + 1; i < n; i++ {
				r := h[i]
				a := r[j]
				for k := start; k < j; k++ {
					a -= r[k] * row[k]
				}
				r[j] = a / row[j]
				row[i] = r[j]
			}
		}
		for i := end; i < n; {
			stop := min(n, i+4)
			first := end
			if stop-i == 4 && i > end {
				newtonUpdate4(&h[i][end], &h[start][end], &h[i][start], stride, end-start, i-end)
				first = i
			}
			for r := i; r < stop; r++ {
				row := h[r]
				for j := first; j <= r; j++ {
					v := row[j]
					for k := start; k < end; k++ {
						v -= row[k] * h[j][k]
					}
					row[j] = v
				}
			}
			i = stop
		}
	}
	return cholSubstitute(h, b, x)
}
