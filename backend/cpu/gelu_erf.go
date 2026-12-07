// The central approximation is adapted from Go's math/erf.go.
// Copyright 2010 The Go Authors. All rights reserved.
// Use of this source code is governed by the BSD-style license in
// internal/simd/LICENSE-Go.
//
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.

package cpu

import (
	"math"
	"runtime"
)

// The central rational approximation follows the operation order of math.Erf
// (Go's fdlibm port). Keep the scalar math call for the other intervals and
// for architectures with a separate Erf implementation.
func geluErf(x float64) float64 {
	a := math.Abs(x)
	if runtime.GOARCH != "s390x" && a >= 0x1p-28 && a < 0.84375 {
		const (
			p0 = 0x1.06eba8214db68p-3
			p1 = -0x1.4cd7d691cb913p-2
			p2 = -0x1.d2a51dbd7194fp-6
			p3 = -0x1.7a291236668e4p-8
			p4 = -0x1.8ead6120016acp-16
			q1 = 0x1.97779cddadc09p-2
			q2 = 0x1.0a54c5536cebap-4
			q3 = 0x1.4d022c4d36b0fp-8
			q4 = 0x1.15dc9221c1a10p-13
			q5 = -0x1.09c4342a26120p-18
		)
		z := a * a
		p := p0 + z*(p1+z*(p2+z*(p3+z*p4)))
		q := 1 + z*(q1+z*(q2+z*(q3+z*(q4+z*q5))))
		y := p / q
		return x + x*y
	}
	return math.Erf(x)
}

// The central path pays an extra branch on every value outside its interval.
// Sample the chunk before choosing it so wide distributions use math.Erf directly.
func geluMostlyCentral[T float32 | float64](input []T) bool {
	const samples = 8
	step := len(input) / samples
	if runtime.GOARCH == "s390x" || step < 16 {
		return false
	}
	central := 0
	for i := range samples {
		a := math.Abs(float64(input[i*step]))
		if a >= 0x1p-28*math.Sqrt2 && a < 0.84375*math.Sqrt2 {
			central++
		}
	}
	return central > samples/2
}

func geluExactForward[T float32 | float64](dst, src []T) {
	if geluMostlyCentral(src) {
		for i, value := range src {
			x := float64(value)
			dst[i] = T(0.5 * x * (1 + geluErf(x/math.Sqrt2)))
		}
		return
	}
	for i, value := range src {
		x := float64(value)
		dst[i] = T(0.5 * x * (1 + math.Erf(x/math.Sqrt2)))
	}
}
