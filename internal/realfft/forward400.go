package realfft

import "math"

// A 400-sample speech window packs into 200 complex values. Factoring
// 200 as 5 × 5 × 8 avoids two full 1024-point Bluestein passes per frame.
var speechFFT = AxisPlan(8)
var speechRoots = func() [200]complex128 {
	var roots [200]complex128
	for i := range roots {
		roots[i] = phase(-2 * math.Pi * float64(i) / 400)
	}
	return roots
}()

// Both radix-five stages use the same twiddles. The shorter stage
// visits every fifth entry of the larger one.
var speechTwiddles = func() [40][4]complex128 {
	var table [40][4]complex128
	for i := range table {
		for j := range table[i] {
			table[i][j] = speechRoot(2 * i * (j + 1))
		}
	}
	return table
}()

// Forward400 computes the nonnegative frequencies of a real 400-point DFT.
// It is unnormalized, like Plan.Apply with inverse=false.
func Forward400(dst *[201]complex128, samples *[400]float64) {
	var w Workspace400
	w.transform(samples)
	packHalfRow(dst[:], 1, w.scratch[:], speechRoots[:])
}

// Power400 computes the squared magnitudes of Forward400 without
// materializing the complex spectrum. Opposite bins share their sums
// and differences but keep their separately rounded rotations.
func Power400(dst *[201]float64, samples *[400]float64) {
	var w Workspace400
	w.Power(dst, samples)
}

// Workspace400 holds the intermediate stages of one speech transform.
// The zero value is ready to use. Each worker needs its own workspace.
type Workspace400 struct {
	scratch, intermediate [200]complex128
}

// Power computes Power400, overwriting both stages before reading them.
func (w *Workspace400) Power(dst *[201]float64, samples *[400]float64) {
	w.transform(samples)
	scratch := &w.scratch
	a, b := real(scratch[0]), imag(scratch[0])
	dst[0], dst[200] = (a+b)*(a+b), (a-b)*(a-b)
	powerBins(dst, scratch)
}

func scalarPowerBins(dst *[201]float64, scratch *[200]complex128) {
	for k := 1; k < 100; k++ {
		z, w := scratch[k], scratch[200-k]
		sr, si := real(z)+real(w), imag(z)-imag(w)
		dr, di := real(z)-real(w), imag(z)+imag(w)
		dst[k] = speechPower(sr, si, di, -dr, speechRoots[k])
		dst[200-k] = speechPower(sr, -si, di, dr, speechRoots[200-k])
	}
	z := scratch[100]
	dst[100] = speechPower(2*real(z), 0, 2*imag(z), 0, speechRoots[100])
}

// Match packHalfRow's rotation before scaling by one half. Explicit
// rounding keeps the same term separate on fused multiply-add targets.
func speechPower(sr, si, oddR, oddI float64, root complex128) float64 {
	r := (sr + (real(root)*oddR - float64(imag(root)*oddI))) * .5
	i := (si + (imag(root)*oddR + float64(real(root)*oddI))) * .5
	return float64(r*r) + i*i
}

func (w *Workspace400) transform(samples *[400]float64) {
	scratch, intermediate := &w.scratch, &w.intermediate
	speechRows(scratch, samples)
	// Combine every fifth row into a 40-point transform, then combine
	// the five interleaved transforms into one contiguous spectrum.
	speechFives(scratch, intermediate)
}

// Gather the interleaved pairs in bit-reversed order and run the
// three fixed butterfly stages without the general plan dispatch.
func speechEight(dst *[8]complex128, x *[400]float64, base int) {
	pair := func(offset int) complex128 { return complex(x[base+offset], x[base+offset+1]) }
	a, b, c, d := pair(0), pair(200), pair(100), pair(300)
	e, f, g, h := pair(50), pair(250), pair(150), pair(350)
	a, b, c, d = a+b, a-b, c+d, c-d
	e, f, g, h = e+f, e-f, g+h, g-h
	w := speechFFT.roots
	// Round the first product in each component as in Plan.radix.
	// An unrolled complex multiply can otherwise fuse the other term.
	mul := func(w, z complex128) complex128 {
		return complex(float64(real(w)*real(z))-imag(w)*imag(z),
			float64(real(w)*imag(z))+imag(w)*real(z))
	}
	d = mul(w[2], d)
	h = mul(w[2], h)
	a, b, c, d = a+c, b+d, a-c, b-d
	e, f, g, h = e+g, mul(w[1], f+h), mul(w[2], e-g), mul(w[3], f-h)
	dst[0], dst[4] = a+e, a-e
	dst[1], dst[5] = b+f, b-f
	dst[2], dst[6] = c+g, c-g
	dst[3], dst[7] = d+h, d-h
}

const (
	speechC1 = 0.30901699437494745
	speechC2 = -0.8090169943749473
	speechS1 = 0.9510565162951535
	speechS2 = 0.5877852522924731
)

func scalarFive(dst, src []complex128, width int) {
	const stride = 40
	step := 40 / width
	for k := range width {
		w := &speechTwiddles[k*step]
		a := src[k]
		b := src[stride+k] * w[0]
		c := src[2*stride+k] * w[1]
		d := src[3*stride+k] * w[2]
		e := src[4*stride+k] * w[3]
		sum1, sum2 := b+e, c+d
		diff1, diff2 := b-e, c-d
		u, v := a+speechScale(speechC1, sum1)+speechScale(speechC2, sum2), speechRotate(speechS1, diff1)+speechRotate(speechS2, diff2)
		x, y := a+speechScale(speechC2, sum1)+speechScale(speechC1, sum2), speechRotate(speechS2, diff1)-speechRotate(speechS1, diff2)
		dst[k] = a + sum1 + sum2
		dst[width+k], dst[4*width+k] = u-v, u+v
		dst[2*width+k], dst[3*width+k] = x-y, x+y
	}
}

func speechRoot(k int) complex128 {
	if k >= 200 {
		return -speechRoots[k-200]
	}
	return speechRoots[k]
}

// The radix-five coefficients are purely real or purely imaginary.
// Round each component before adding to preserve the complex product.
func speechScale(s float64, z complex128) complex128 {
	return complex(float64(s*real(z)), float64(s*imag(z)))
}
func speechRotate(s float64, z complex128) complex128 {
	return complex(float64(-s*imag(z)), float64(s*real(z)))
}
