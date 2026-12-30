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

func filter16(out, samples []float32, weights []float64, span, step int) {
	filter8(out, samples[:span], weights)
	filter8(out[8:], samples[step:step+span], weights)
}
