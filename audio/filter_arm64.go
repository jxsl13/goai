//go:build !purego

package audio

//go:noescape
func convolve8(out, samples *float32, weights *float64, taps int)

func filter8(out, samples []float32, weights []float64) {
	convolve8(&out[0], &samples[0], &weights[0], len(samples))
}

//go:noescape
func convolve16(out, samples *float32, weights *float64, taps, step, period int)

func filter16(out, samples []float32, weights []float64, span, step, period int) {
	convolve16(&out[0], &samples[0], &weights[0], span, step, period)
}

const wideFilter = true

//go:noescape
func filter32(out, samples *float32, weights *float64, taps, shift, period int)
