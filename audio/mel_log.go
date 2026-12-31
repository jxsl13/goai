package audio

import "math"

// Reduce the mantissa to a small relative displacement from the
// midpoint of one of 256 equal intervals in [1,2).
var melLogTable = func() [256]struct{ inv, log float64 } {
	var table [256]struct{ inv, log float64 }
	for i := range table {
		c := 1 + (float64(i)+0.5)/256
		table[i].inv = 1 / c
		table[i].log = math.Log10(c)
	}
	return table
}()

// melLog returns log10 of a band energy, floored at -10. Finite float32
// input and the 400-point transform keep non-floored energies normal.
func melLog(x float64) float32 {
	if x <= 1e-10 {
		return -10
	}
	bits := math.Float64bits(x)
	exp := int(bits>>52) - 1023
	t := melLogTable[byte(bits>>44)]
	m := math.Float64frombits(bits&((1<<52)-1) | 0x3ff0000000000000)
	r := m*t.inv - 1
	// |r| <= 1/512. The neglected log10 series tail is below 3e-15.
	y := float64(exp)*(math.Log10E*math.Ln2) + t.log + r*(math.Log10E+r*(-math.Log10E/2+r*(math.Log10E/3-r*(math.Log10E/4))))
	// The low 29 bits locate y between adjacent float32 values.
	// Within 32768 double ulps of a midpoint, or near zero where
	// absolute error dominates, use the original logarithm. At |y|
	// >= 1/32 this guard spans at least 2^-42 in absolute terms.
	const half = 1 << 28
	const guard = 1 << 15
	if math.Abs(y) < 1.0/32 || (math.Float64bits(y)+guard-half)&(2*half-1) <= 2*guard {
		return float32(math.Log10(x))
	}
	return float32(y)
}
