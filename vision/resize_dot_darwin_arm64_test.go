//go:build !purego

package vision

import (
	"slices"
	"testing"
)

func TestDotWeightPacking(t *testing.T) {
	values := []int32{-0x808080, -0x800000, -0x8081, -0x8080, -65536, -257, -256, -129, -128, -1, 0, 1, 127, 128, 255, 256, 257, 32767, 32768, 32895, 32896, 65536, 1 << 22, 0x7f7f7f}
	w := slices.Clone(values)
	prepareDots([]bicubicTap{{weights: w}}, 64)
	for i, want := range values {
		start := i / 16 * 16
		stride := min(16, len(w)-start) / 4
		var got int32
		for j := range 3 {
			digit := int8(w[start+j*stride+(i%16)/4] >> (8 * (i % 4)))
			got += int32(digit) << (8 * j)
		}
		if got != want {
			t.Fatalf("weight %d unpacked as %d", want, got)
		}
	}
	for _, bad := range []int32{-0x808081, 0x7f7f80} {
		first := slices.Clone(values)
		prepareDots([]bicubicTap{{weights: first}, {weights: values}, {weights: []int32{bad}}}, 64)
		if !slices.Equal(first, values) {
			t.Fatal("partially packed an unsupported bank")
		}
	}
	if nativeResample.prepare != nil {
		t.Log("FEAT_I8MM enabled")
	}
}
