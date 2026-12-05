//go:build goexperiment.simd

package cpu

import "testing"

func TestShortSIMDF32ProjectionMatchesDenseLongAVX512(t *testing.T) {
	if !gemmHasAVX512 {
		t.Skip("AVX-512 unavailable")
	}
	checkSIMDF32ProjectionMatchesDense(t, 129, 516, 576)
	checkSIMDF32ProjectionMatchesDense(t, 129, 516, 192)
}
