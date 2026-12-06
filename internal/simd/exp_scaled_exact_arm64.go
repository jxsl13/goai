//go:build arm64 && goexperiment.simd

// Based on math/exp_arm64.s from the Go standard library.
// Copyright 2017 The Go Authors. All rights reserved. See LICENSE-Go.

package simd

import (
	"math"
	"simd/archsimd"
)

// TryExpScaledF64Exact fills dst with math.Exp(scale*src[i]), including for
// identical slices. Exceptional inputs use Go's scalar implementation.
func TryExpScaledF64Exact(dst, src []float64, scale float64) bool {
	dst = dst[:len(src)]
	scaleVec := archsimd.BroadcastFloat64x2(scale)
	// Match the scalar FMAs and argument reduction before adjusting the exponent.
	log2e := archsimd.BroadcastFloat64x2(math.Log2E)
	ln2Hi := archsimd.BroadcastFloat64x2(expArm64Ln2Hi)
	ln2Lo := archsimd.BroadcastFloat64x2(expArm64Ln2Lo)
	p1 := archsimd.BroadcastFloat64x2(expArm64P1)
	p2 := archsimd.BroadcastFloat64x2(expArm64P2)
	p3 := archsimd.BroadcastFloat64x2(expArm64P3)
	p4 := archsimd.BroadcastFloat64x2(expArm64P4)
	p5 := archsimd.BroadcastFloat64x2(expArm64P5)
	half := archsimd.BroadcastFloat64x2(0.5)
	minusHalf := half.Neg()
	zero := archsimd.BroadcastFloat64x2(0)
	one := archsimd.BroadcastFloat64x2(1)
	two := archsimd.BroadcastFloat64x2(2)
	nearZeroLo := archsimd.BroadcastFloat64x2(-0x1p-28)
	nearZeroHi := nearZeroLo.Neg()
	i := 0
	for ; i+2 <= len(src); i += 2 {
		a, b := scale*src[i], scale*src[i+1]
		if !(a >= -700 && a <= 700 && b >= -700 && b <= 700) {
			dst[i], dst[i+1] = math.Exp(a), math.Exp(b)
			continue
		}
		x := archsimd.LoadFloat64x2(src[i:]).Mul(scaleVec)
		bias := minusHalf.IfElse(x.Less(zero), half)
		k := x.MulAdd(log2e, bias).ConvertToInt64()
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
		// In this range the power-of-two adjustment keeps the result normal.
		scaled := y.ToBits().Add(k.ToBits().ShiftAllLeft(52)).BitsToFloat64()
		near := x.Greater(nearZeroLo).And(x.Less(nearZeroHi))
		one.Add(x).IfElse(near, scaled).Store(dst[i:])
	}
	if i < len(src) {
		dst[i] = math.Exp(scale * src[i])
	}
	return true
}
