//go:build !goexperiment.simd

package cpu

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/jxsl13/goai/internal/simd"
)

func TestPortableARM64Float64AttentionMatchesScalar(t *testing.T) {
	native := mhaF64Vector
	t.Cleanup(func() { mhaF64Vector = native })
	const heads, rep = 4, 2
	for _, scenario := range []struct {
		name      string
		dk, sk    int
		causal    bool
		window    int
		exception float64
	}{
		{name: "causal grouped tail", dk: 64, sk: 131, causal: true},
		{name: "causal offset window", dk: 64, sk: 169, causal: true, window: 11},
		{name: "noncausal grouped tail", dk: 36, sk: 131},
		{name: "large finite fallback", dk: 64, sk: 131, exception: math.MaxFloat64},
		{name: "NaN fallback", dk: 64, sk: 131, exception: math.Float64frombits(0x7ff8000000001234)},
	} {
		t.Run(scenario.name, func(t *testing.T) {
			const sq = 131
			dk := scenario.dk
			geo := mhaGeo{
				sq: sq, sk: scenario.sk, dm: heads * dk, kvDM: heads / rep * dk,
				dk: dk, heads: heads, rep: rep, scale: 1 / math.Sqrt(float64(dk)),
				off: scenario.sk - sq, causal: scenario.causal, window: scenario.window,
			}
			rng := rand.New(rand.NewPCG(19, 39))
			input := func(size int) []float64 {
				data := make([]float64, size)
				for i := range data {
					data[i] = rng.Float64() - 0.5
				}
				data[0] = math.Copysign(0, -1)
				data[1] = math.SmallestNonzeroFloat64
				return data
			}
			q, g := input(geo.sq*geo.dm), input(geo.sq*geo.dm)
			k, v := input(geo.sk*geo.kvDM), input(geo.sk*geo.kvDM)
			if scenario.exception != 0 {
				k[3] = scenario.exception
			}
			check := func(name string, got, want []float64) {
				t.Helper()
				for i, value := range got {
					if math.Float64bits(value) != math.Float64bits(want[i]) {
						t.Fatalf("%s[%d] = %016x, want %016x", name, i, math.Float64bits(value), math.Float64bits(want[i]))
					}
				}
			}
			got, want := make([]float64, len(q)), make([]float64, len(q))
			mhaFwd(q, k, v, want, geo)
			used := mhaForwardVector(q, k, v, got, geo, native, mhaBoundedF64Inputs, simd.ExpSumF64Exact)
			if used != (scenario.exception == 0 && dk%32 == 0) {
				t.Fatalf("native forward selected = %t", used)
			}
			if !used {
				mhaFwd(q, k, v, got, geo)
			}
			check("output", got, want)

			if geo.sq != geo.sk {
				return
			}
			run := func() [3][]float64 {
				dq, dk, dv := make([]float64, len(q)), make([]float64, len(k)), make([]float64, len(v))
				mhaBwd(q, k, v, g, dq, dk, dv, geo)
				return [3][]float64{dq, dk, dv}
			}
			mhaF64Vector = nil
			wantGrad := run()
			mhaF64Vector = native
			if used := mhaSelectBackwardKernels(q, k, v, g, geo) != nil; used != (scenario.exception == 0) {
				t.Fatalf("native backward selected = %t", used)
			}
			gotGrad := run()
			for i, name := range []string{"dQ", "dK", "dV"} {
				check(name, gotGrad[i], wantGrad[i])
			}
		})
	}
}
