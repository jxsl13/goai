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

// Forward400 computes the nonnegative frequencies of a real 400-point DFT.
// It is unnormalized, like Plan.Apply with inverse=false.
func Forward400(dst *[201]complex128, samples *[400]float64) {
	var scratch [200]complex128
	for i := range 25 {
		row := scratch[i*8:][:8]
		for j := range row {
			k := 2 * (i + 25*j)
			row[j] = complex(samples[k], samples[k+1])
		}
		speechFFT.Apply(row, false)
	}
	// Combine every fifth row into a 40-point transform, then combine
	// the five interleaved transforms into one contiguous spectrum.
	var intermediate [200]complex128
	for i := range 5 {
		radixFive(intermediate[i*40:][:40], scratch[i*8:], 8, 40)
	}
	radixFive(scratch[:], intermediate[:], 40, 40)
	packHalfRow(dst[:], 1, scratch[:], speechRoots[:])
}

func radixFive(dst, src []complex128, width, stride int) {
	const (
		c1 = 0.30901699437494745
		c2 = -0.8090169943749473
		s1 = 0.9510565162951535i
		s2 = 0.5877852522924731i
	)
	for k := range width {
		j := k * (400 / (5 * width))
		a := src[k]
		b := src[stride+k] * speechRoots[j]
		c := src[2*stride+k] * speechRoot(2*j)
		d := src[3*stride+k] * speechRoot(3*j)
		e := src[4*stride+k] * speechRoot(4*j)
		sum1, sum2 := b+e, c+d
		diff1, diff2 := b-e, c-d
		u, v := a+c1*sum1+c2*sum2, s1*diff1+s2*diff2
		x, y := a+c2*sum1+c1*sum2, s2*diff1-s1*diff2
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
