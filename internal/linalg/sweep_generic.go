//go:build !arm64 || purego || race

package linalg

// The left output of a rotation becomes the right input of the
// next pair. Carry all eight values through the sweep.
func rotateEight(z []float64, high int, pairs []rotation) {
	i := (high + 1) * 8
	x := z[i:][:8]
	b0, b1, b2, b3 := x[0], x[1], x[2], x[3]
	b4, b5, b6, b7 := x[4], x[5], x[6], x[7]
	for _, r := range pairs {
		i -= 8
		y := z[i:][:16]
		a0, a1, a2, a3 := y[0], y[1], y[2], y[3]
		a4, a5, a6, a7 := y[4], y[5], y[6], y[7]
		y[8] = r.sin*a0 + float64(r.cos*b0)
		y[9] = r.sin*a1 + float64(r.cos*b1)
		y[10] = r.sin*a2 + float64(r.cos*b2)
		y[11] = r.sin*a3 + float64(r.cos*b3)
		y[12] = r.sin*a4 + float64(r.cos*b4)
		y[13] = r.sin*a5 + float64(r.cos*b5)
		y[14] = r.sin*a6 + float64(r.cos*b6)
		y[15] = r.sin*a7 + float64(r.cos*b7)
		b0 = r.cos*a0 - r.sin*b0
		b1 = r.cos*a1 - r.sin*b1
		b2 = r.cos*a2 - r.sin*b2
		b3 = r.cos*a3 - r.sin*b3
		b4 = r.cos*a4 - r.sin*b4
		b5 = r.cos*a5 - r.sin*b5
		b6 = r.cos*a6 - r.sin*b6
		b7 = r.cos*a7 - r.sin*b7
	}
	*(*[8]float64)(z[i:]) = [8]float64{b0, b1, b2, b3, b4, b5, b6, b7}
}

func rankTwoPrefix(_, _, _ []float64, _, _ float64) int { return 0 }

const basisWidth = 4
const useEigenPanels = false

func basis16(_, _ *float64, _ int, _ *float64) { panic("unreachable") }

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

func projectNext16(_, _, _, _ *float64, _ int) { panic("unreachable") }
