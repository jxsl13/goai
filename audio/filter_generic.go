//go:build !arm64 || purego

package audio

func filter8(out, samples []float32, w []float64) {
	var a, b, c, d, e, f, g, h float64
	for _, sample := range samples {
		x := float64(sample)
		row := (*[8]float64)(w)
		a += x * row[0]
		b += x * row[1]
		c += x * row[2]
		d += x * row[3]
		e += x * row[4]
		f += x * row[5]
		g += x * row[6]
		h += x * row[7]
		w = w[8:]
	}
	*(*[8]float32)(out) = [8]float32{float32(a), float32(b), float32(c), float32(d), float32(e), float32(f), float32(g), float32(h)}
}

func filter16(out, samples []float32, weights []float64, span, step, period int) {
	var a, b, c, d, e, f, g, h, l, m, n, o, p, q, r, t float64
	second := samples[step:][:span]
	for i, v := range samples[:span] {
		x, y := float64(v), float64(second[i])
		w := (*[8]float64)(weights)
		a += x * w[0]
		b += x * w[1]
		c += x * w[2]
		d += x * w[3]
		e += x * w[4]
		f += x * w[5]
		g += x * w[6]
		h += x * w[7]
		l += y * w[0]
		m += y * w[1]
		n += y * w[2]
		o += y * w[3]
		p += y * w[4]
		q += y * w[5]
		r += y * w[6]
		t += y * w[7]
		weights = weights[8:]
	}
	*(*[8]float32)(out) = [8]float32{float32(a), float32(b), float32(c), float32(d), float32(e), float32(f), float32(g), float32(h)}
	*(*[8]float32)(out[period:]) = [8]float32{float32(l), float32(m), float32(n), float32(o), float32(p), float32(q), float32(r), float32(t)}
}

const wideFilter = false

func filter32(_, _ *float32, _ *float64, _, _, _ int) { panic("unreachable") }

func (f *filterBank) variableBlocks(_, _ []float32, lo, _ int) int { return lo }
