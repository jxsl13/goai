//go:build !arm64 || purego || race

package linalg

func rotateEight(_ []float64, _ int, _ []rotation) bool { return false }

func rankTwoPrefix(_, _, _ []float64, _, _ float64) int { return 0 }

const useEigenPanels = false

func basisPanels(_, _, _ []float64, _ []int, _, _ int) bool { return false }

func symmetric8(_, _, _, _ *float64, _, _ int) { panic("unreachable") }
func rankTwo4(_, _, _ *float64, _, _, _ int)   { panic("unreachable") }
func basis4(_, _ *float64, _ int, _ *float64)  { panic("unreachable") }

// Each rotation leaves its second output as the next input. Keep
// four independent chains in registers and share the rotation loads.
func (t *rotationLog) reversePanel(panel []float64, order []int) {
	clear(panel)
	for col, id := range order {
		panel[4*id+col] = 1
	}
	end := len(t.pairs)
	for j := len(t.sweeps) - 1; j >= 0; j-- {
		sw := t.sweeps[j]
		count := end - sw.offset
		if count == 0 {
			continue
		}
		x := panel[4*(sw.high-count+1) : 4*(sw.high+2)]
		a, b, c, d := x[0], x[1], x[2], x[3]
		for i := end - 1; i >= sw.offset; i-- {
			r := t.pairs[i]
			u, v, w, y := x[4], x[5], x[6], x[7]
			// Round the cosine product first, matching scalar replay
			// on ARM64 even when the compiler contracts the addition.
			x[0] = float64(r.cos*a) + r.sin*u
			x[1] = float64(r.cos*b) + r.sin*v
			x[2] = float64(r.cos*c) + r.sin*w
			x[3] = float64(r.cos*d) + r.sin*y
			a = r.cos*u - r.sin*a
			b = r.cos*v - r.sin*b
			c = r.cos*w - r.sin*c
			d = r.cos*y - r.sin*d
			x = x[4:]
		}
		x[0], x[1], x[2], x[3] = a, b, c, d
		end = sw.offset
	}
}
