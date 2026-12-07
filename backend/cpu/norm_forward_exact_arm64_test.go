package cpu

import (
	"math"
	"slices"
	"strconv"
	"testing"
)

func TestNormForwardExactNEONBits(t *testing.T) {
	for _, width := range []int{33, 64, 69, 512} {
		t.Run(strconv.Itoa(width), func(t *testing.T) {
			x, gamma, beta := make([]float32, width), make([]float32, width), make([]float32, width)
			for i := range x {
				x[i] = float32(i*29%113-56) / 17
				gamma[i] = float32(i*41%103-51) / 31
				beta[i] = float32(i*19%137-68) / 23
			}
			x[1], gamma[3] = -math.SmallestNonzeroFloat32, math.Float32frombits(0x80000000)
			sum := sumF32(x)
			mean := sum / float64(width)
			checkReduction := func(name string, got, want float64, used bool) {
				t.Helper()
				wantNEON := width >= normExactMinWidth && width%4 == 0
				if used != wantNEON || used && math.Float64bits(got) != math.Float64bits(want) {
					t.Fatalf("%s: used=%v sum=%x, want used=%v sum=%x", name, used, got, wantNEON, want)
				}
			}
			gotSum, used := normSumF32Exact(x)
			checkReduction("mean", gotSum, sum, used)
			gotSum, used = normSumSqF32Exact(x)
			checkReduction("squares", gotSum, sumSqF32(x), used)
			gotSum, used = normVarSumF32Exact(x, mean)
			checkReduction("variance", gotSum, varSumF32(x, mean), used)
			if normF32ForwardFast {
				return
			}
			got, want := make([]float32, width), make([]float32, width)
			check := func(name string) {
				t.Helper()
				if !slices.EqualFunc(got, want, func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
					t.Fatalf("%s output differs from the scalar kernel", name)
				}
			}
			const eps = 1e-5
			layerNormFwdF32Fast(x, gamma, beta, got, 1, width, eps)
			layerNormFwd(x, gamma, beta, want, 1, width, eps)
			check("layer norm")
			rmsNormFwdF32Fast(x, gamma, got, 1, width, eps)
			rmsNormFwd(x, gamma, want, 1, width, eps)
			check("RMS norm")
		})
	}
}
