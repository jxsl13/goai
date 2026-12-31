//go:build !purego && !race

package linalg

import "github.com/jxsl13/goai/internal/parallel"

func rotateEight(z []float64, high int, pairs []rotation) bool {
	rotateStrip(&z[(high+1)*8], 8, &pairs[0], len(pairs))
	return true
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

const useEigenPanels = true

// Interleave sixteen independent columns so both reflector passes
// stream contiguous memory. Reuse one padded panel per worker.
func basisPanels(q, z, d []float64, first []int, n, parts int) bool {
	if n < 96 {
		return false
	}
	active := false
	for _, v := range d {
		if v != 0 {
			active = true
			break
		}
	}
	if !active {
		for i := range n {
			q[i*n+i] = 1
		}
		return true
	}
	parts = min(parts, (n+15)/16)
	parallel.Rows(parts, func(lo, hi int) {
		panel := make([]float64, n*16)
		for part := lo; part < hi; part++ {
			for col := part * 16; col < n; col += 16 * parts {
				clear(panel)
				width := min(16, n-col)
				for c := range width {
					panel[(col+c)*16+c] = 1
				}
				for i := col + 1; i < n; i++ {
					if d[i] == 0 {
						continue
					}
					start := first[i]
					basis16(&panel[start*16], &z[i*n+start], i-start, &scaledReflector(z, n, i)[start])
				}
				for k := range n {
					for c, v := range panel[k*16:][:width] {
						q[(col+c)*n+k] = v
					}
				}
			}
		}
	})
	return true
}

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
