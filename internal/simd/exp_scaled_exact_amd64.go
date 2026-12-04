//go:build amd64 && goexperiment.simd

// Based on math/exp_amd64.s from the Go standard library.
// Copyright 2010 The Go Authors. All rights reserved. See LICENSE-Go.

package simd

import (
	"math"
	"simd/archsimd"
)

// TryExpScaledF64Exact fills dst with math.Exp(scale*src[i]), including for
// identical slices. It returns false without writing when AVX2/FMA is unavailable.
func TryExpScaledF64Exact(dst, src []float64, scale float64) bool {
	if !archsimd.X86.AVX2() || !archsimd.X86.FMA() {
		return false
	}
	dst = dst[:len(src)]
	broadcast := archsimd.BroadcastFloat64x4
	scaleVec := broadcast(scale)
	low, high := broadcast(-700), broadcast(700)
	log2e := broadcast(math.Log2E)
	negHi := broadcast(-0.69314718055966295651160180568695068359375)
	negLo := broadcast(-0.28235290563031577122588448175013436025525412068e-12)
	sixteenth := broadcast(0.0625)
	one, two := broadcast(1), broadcast(2)
	c2, c3 := broadcast(1.0/2), broadcast(1.0/6)
	c4, c5 := broadcast(1.0/24), broadcast(1.0/120)
	c6, c7, c8 := broadcast(1.0/720), broadcast(1.0/5040), broadcast(1.0/40320)
	bias := archsimd.BroadcastInt32x4(1023)
	i := 0
	for ; i+4 <= len(src); i += 4 {
		x := archsimd.LoadFloat64x4(src[i:]).Mul(scaleVec)
		if x.GreaterEqual(low).And(x.LessEqual(high)).ToBits() != 0xf {
			archsimd.ClearAVXUpperBits()
			for j := range 4 {
				dst[i+j] = math.Exp(scale * src[i+j])
			}
			continue
		}
		k := x.Mul(log2e).Round()
		r := k.MulAdd(negHi, x)
		r = k.MulAdd(negLo, r).Mul(sixteenth)
		// Match the FMA branch of Go's scalar polynomial and four
		// squarings. The last multiply-add is fused in the scalar kernel.
		q := c8.MulAdd(r, c7)
		q = q.MulAdd(r, c6)
		q = q.MulAdd(r, c5)
		q = q.MulAdd(r, c4)
		q = q.MulAdd(r, c3)
		q = q.MulAdd(r, c2)
		q = q.MulAdd(r, one)
		y := r.Mul(q)
		y = y.Mul(y.Add(two))
		y = y.Mul(y.Add(two))
		y = y.Mul(y.Add(two))
		y = y.MulAdd(y.Add(two), one)
		pow2 := k.ConvertToInt32().Add(bias).ExtendToInt64().ShiftAllLeft(52).AsFloat64x4()
		y.Mul(pow2).Store(dst[i:])
	}
	archsimd.ClearAVXUpperBits()
	for ; i < len(src); i++ {
		dst[i] = math.Exp(scale * src[i])
	}
	return true
}
