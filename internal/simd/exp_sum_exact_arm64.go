//go:build arm64 && goexperiment.simd

// Based on math/exp_arm64.s from the Go standard library.
// Copyright 2017 The Go Authors. All rights reserved. See LICENSE-Go.

package simd

import (
	"math"
	"simd/archsimd"
)

const (
	expArm64Ln2Hi = 6.93147180369123816490e-01
	expArm64Ln2Lo = 1.90821492927058770002e-10
	expArm64P1    = 1.66666666666666657415e-01
	expArm64P2    = -2.77777777770155933842e-03
	expArm64P3    = 6.61375632143793436117e-05
	expArm64P4    = -1.65339022054652515390e-06
	expArm64P5    = 4.13813679705723846039e-08
)

// ExpSumF64Exact computes exp(src[i]-bias) and sums in input order with math.Exp precision.
// dst may be nil for a sum only, or it may alias src exactly.
// Inputs in [-700, 0] use Go's ARM64 range reduction and rational approximation
// in two parallel lanes. Other inputs use math.Exp.
func ExpSumF64Exact(dst, src []float64, bias float64) float64 {
	if dst != nil {
		dst = dst[:len(src)]
	}
	shift := archsimd.BroadcastFloat64x2(bias)
	// Match the scalar FMAs and argument reduction before adjusting the exponent.
	log2e := archsimd.BroadcastFloat64x2(math.Log2E)
	ln2Hi := archsimd.BroadcastFloat64x2(expArm64Ln2Hi)
	ln2Lo := archsimd.BroadcastFloat64x2(expArm64Ln2Lo)
	p1 := archsimd.BroadcastFloat64x2(expArm64P1)
	p2 := archsimd.BroadcastFloat64x2(expArm64P2)
	p3 := archsimd.BroadcastFloat64x2(expArm64P3)
	p4 := archsimd.BroadcastFloat64x2(expArm64P4)
	p5 := archsimd.BroadcastFloat64x2(expArm64P5)
	minusHalf := archsimd.BroadcastFloat64x2(-0.5)
	one := archsimd.BroadcastFloat64x2(1)
	two := archsimd.BroadcastFloat64x2(2)
	nearZeroLo := archsimd.BroadcastFloat64x2(-0x1p-28)
	var sum float64
	for len(src) >= 2 {
		a, b := src[0]-bias, src[1]-bias
		if !(a >= -700 && a <= 0 && b >= -700 && b <= 0) {
			a, b = math.Exp(a), math.Exp(b)
			if dst != nil {
				dst[0], dst[1] = a, b
				dst = dst[2:]
			}
			sum += a
			sum += b
			src = src[2:]
			continue
		}
		x := archsimd.LoadFloat64x2(src).Sub(shift)
		k := x.MulAdd(log2e, minusHalf).ConvertToInt64()
		fk := k.ConvertToFloat64()
		hi := fk.Neg().MulAdd(ln2Hi, x)
		lo := fk.Mul(ln2Lo)
		r := hi.Sub(lo)
		t := r.Mul(r)
		p := t.MulAdd(p5, p4)
		p = t.MulAdd(p, p3)
		p = t.MulAdd(p, p2)
		p = t.MulAdd(p, p1)
		c := t.Neg().MulAdd(p, r)
		y := one.Sub(lo.Sub(r.Mul(c).Div(two.Sub(c))).Sub(hi))
		// With x in [-700, 0], both y and the scaled result are normal numbers.
		scaled := y.ToBits().Add(k.ToBits().ShiftAllLeft(52)).BitsToFloat64()
		out := one.Add(x).IfElse(x.Greater(nearZeroLo), scaled)
		if dst != nil {
			out.Store(dst)
			dst = dst[2:]
		}
		sum += out.GetElem(0)
		sum += out.GetElem(1)
		src = src[2:]
	}
	if len(src) > 0 {
		e := math.Exp(src[0] - bias)
		if dst != nil {
			dst[0] = e
		}
		sum += e
	}
	return sum
}
