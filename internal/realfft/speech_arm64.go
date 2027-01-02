//go:build !purego

package realfft

// The first two stages store each pair as (r0,r1), (i0,i1).
const speechPacked = true

// Pack real and imaginary parts separately for pairs of adjacent frequencies.
// The short pass reads every fifth rotation of the long pass.
type fivePair [4][2][2]float64

func fiveTable(width int) []fivePair {
	table := make([]fivePair, width/2)
	for k := range width {
		for j, z := range speechTwiddles[k*(40/width)] {
			table[k/2][j][0][k%2] = real(z)
			table[k/2][j][1][k%2] = imag(z)
		}
	}
	return table
}

var shortFive, longFive = fiveTable(8), fiveTable(40)
var fiveFactors = [4]float64{speechC1, speechC2, speechS1, speechS2}

//go:noescape
func fivePairs(dst, src *complex128, rotations *fivePair, factors *[4]float64, width, stride int)

//go:noescape
func speechShort(dst, src *complex128, rotations *fivePair, factors *[4]float64, width, stride int)

//go:noescape
func speechLong(dst, src *complex128, rotations *fivePair, factors *[4]float64, width, stride int)

func speechFives(scratch, intermediate *[200]complex128) {
	speechShort(&intermediate[0], &scratch[0], &shortFive[0], &fiveFactors, 8, 40)
	speechLong(&scratch[0], &intermediate[0], &longFive[0], &fiveFactors, 40, 40)
}

// Both rotations for each pair of bins, in increasing and decreasing
// frequency order. The kernel uses both signs of dr.
var powerRotations = func() [50][4][2]float64 {
	var table [50][4][2]float64
	for i := range 100 {
		a, b := speechRoots[i+1], speechRoots[199-i]
		p := &table[i/2]
		p[0][i%2], p[1][i%2] = real(a), imag(a)
		p[2][i%2], p[3][i%2] = real(b), imag(b)
	}
	return table
}()

//go:noescape
func powerPairs(dst *[201]float64, scratch *[200]complex128, rotations *[50][4][2]float64)

func powerBins(dst *[201]float64, scratch *[200]complex128) {
	powerPairs(dst, scratch, &powerRotations)
}

// A complex pair [x,y] multiplies by [r,r] and its swapped lanes
// [y,x] multiply by [-i,i]. Keep the real product rounded first.
var rowRotations = func() [3][4]float64 {
	var table [3][4]float64
	for i := range table {
		z := speechFFT.roots[i+1]
		table[i] = [4]float64{real(z), real(z), -imag(z), imag(z)}
	}
	return table
}()

//go:noescape
func eightRows(dst *[200]complex128, samples *[400]float64, rotations *[3][4]float64)

func speechRows(scratch *[200]complex128, samples *[400]float64) {
	eightRows(scratch, samples, &rowRotations)
}
