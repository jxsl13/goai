//go:build !arm64 || purego

package realfft

func radixFive(dst, src []complex128, width int) {
	scalarFive(dst, src, width)
}

func powerBins(dst *[201]float64, scratch *[200]complex128) {
	scalarPowerBins(dst, scratch)
}

func speechRows(scratch *[200]complex128, samples *[400]float64) {
	for i := range 25 {
		speechEight((*[8]complex128)(scratch[i*8:]), samples, i*2)
	}
}
