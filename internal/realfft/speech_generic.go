//go:build !arm64 || purego

package realfft

const speechPacked = false

func speechFives(scratch, intermediate *[200]complex128) {
	for i := range 5 {
		scalarFive(intermediate[i*40:][:40], scratch[i*8:], 8)
	}
	scalarFive(scratch[:], intermediate[:], 40)
}

func powerBins(dst *[201]float64, scratch *[200]complex128) {
	scalarPowerBins(dst, scratch)
}

func speechRows(scratch *[200]complex128, samples *[400]float64) {
	for i := range 25 {
		speechEight((*[8]complex128)(scratch[i*8:]), samples, i*2)
	}
}
