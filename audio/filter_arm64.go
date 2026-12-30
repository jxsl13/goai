//go:build !purego

package audio

//go:noescape
func convolve8(out, samples *float32, weights *float64, taps int)

func filter8(out, samples []float32, weights []float64) {
	convolve8(&out[0], &samples[0], &weights[0], len(samples))
}

//go:noescape
func convolve16(out, samples *float32, weights *float64, taps, step int)

func filter16(out, samples []float32, weights []float64, span, step int) {
	convolve16(&out[0], &samples[0], &weights[0], span, step)
}
