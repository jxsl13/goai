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

//go:noescape
func variable16(out *float32, src *[4]*float32, rows *[16]*float64, pairs int)

// Four groups of four outputs share source streams. Shift the
// coefficient pointers into the preceding zero gap by each lane's
// starting offset. The trailing gap covers the remaining samples.
func (f *filterBank) variableBlocks(out, samples []float32, lo, hi int) int {
	span := 2*f.radius + f.pad
	for ; lo+16 <= hi; lo += 16 {
		var rows [16]*float64
		var sources [4]*float32
		var base int
		for j := range rows {
			start, offset := f.location(lo + j)
			if j%4 == 0 {
				base = start
				if base+span > len(samples) {
					return lo
				}
				sources[j/4] = &samples[base]
			}
			rows[j] = &f.weights[offset-(start-base)]
		}
		variable16(&out[lo], &sources, &rows, span/2)
	}
	return lo
}
