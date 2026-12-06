//go:build arm64

package gguf

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestDotQ6KNeonKnownValues(t *testing.T) {
	const blocks = 3
	x := [blocks * qkK]float32{}
	raw := [blocks * q6kBlockSize]byte{}
	for i := range x {
		x[i] = 1
	}
	for block, factor := range [...]uint16{0x3c00, 0x4000, 0x0001} {
		b := raw[block*q6kBlockSize:][:q6kBlockSize]
		for i := range 128 {
			b[i] = 0x11 // low nibbles of all four streams are one
		}
		for i := 128; i < 192; i++ {
			b[i] = 0xaa // high two bits of all four streams are two: q6=33
		}
		for i := 192; i < 208; i++ {
			b[i] = 1
		}
		binary.LittleEndian.PutUint16(b[208:], factor)
	}
	got := dotQ6KNeon(&x[0], &raw[0], &qKByteToF32Indexes[0], blocks)
	want := float64(qkK) * (3 + math.Ldexp(1, -24))
	if got != want {
		t.Fatalf("dotQ6KNeon = %.17g, want %.17g", got, want)
	}
}
