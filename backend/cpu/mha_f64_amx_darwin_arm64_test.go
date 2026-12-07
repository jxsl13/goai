//go:build !goexperiment.simd

package cpu

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestFloat64AMXAttentionMatchesScalar(t *testing.T) {
	if mhaForwardF64AMX == nil {
		t.Skip("physical M2 AMX is unavailable")
	}
	const sq, dk, heads = 256, 64, 4
	for _, scenario := range []struct {
		name      string
		sk, rep   int
		causal    bool
		window    int
		saved     bool
		exception float64
	}{
		{name: "causal grouped", sk: sq, rep: 2, causal: true, saved: true},
		{name: "causal offset", sk: 288, rep: 1, causal: true},
		{name: "noncausal grouped", sk: 288, rep: 2},
		{name: "window fallback", sk: sq, rep: 1, causal: true, window: 16},
		{name: "ragged key tiles fallback", sk: 287, rep: 1, causal: true},
		{name: "NaN fallback", sk: sq, rep: 1, causal: true, exception: math.Float64frombits(0x7ff8000000000034)},
		{name: "large finite fallback", sk: sq, rep: 1, causal: true, exception: math.MaxFloat64},
	} {
		t.Run(scenario.name, func(t *testing.T) {
			geo := mhaGeo{
				sq: sq, sk: scenario.sk, dm: heads * dk, kvDM: heads / scenario.rep * dk,
				dk: dk, heads: heads, rep: scenario.rep, scale: 0.125,
				off: scenario.sk - sq, causal: scenario.causal, window: scenario.window,
			}
			rng := rand.New(rand.NewPCG(9, 21))
			input := func(n int) []float64 {
				values := make([]float64, n)
				for i := range values {
					values[i] = rng.Float64() - 0.5
				}
				values[0] = math.Copysign(0, -1)
				values[1] = math.SmallestNonzeroFloat64
				return values
			}
			q, k, v := input(sq*geo.dm), input(geo.sk*geo.kvDM), input(geo.sk*geo.kvDM)
			// Produce subnormal outputs across complete and ragged causal prefixes.
			for j := range geo.sk {
				v[j*geo.kvDM+3] = math.SmallestNonzeroFloat64 * float64(j%7-3)
			}
			if scenario.exception != 0 {
				k[3] = scenario.exception
			}
			want, got := make([]float64, len(q)), make([]float64, len(q))
			mhaFwd(q, k, v, want, geo)
			if scenario.saved {
				first := sq / 2
				cells := mhaCausalRowOffset(sq) - mhaCausalRowOffset(first)
				geo.savedF64 = &gptSavedF64Attention{
					data: make([]float64, heads*cells), firstRow: first, headCells: cells,
				}
			}
			used := mhaForwardF64AMX(q, k, v, got, geo)
			if used != (scenario.sk%32 == 0 && scenario.window == 0 && scenario.exception == 0) {
				t.Fatalf("AMX selected = %t", used)
			}
			if !used {
				return
			}
			for i, value := range got {
				if math.Float64bits(value) != math.Float64bits(want[i]) {
					t.Fatalf("output[%d] = %016x, want %016x", i, math.Float64bits(value), math.Float64bits(want[i]))
				}
			}
			if scenario.saved {
				saved := geo.savedF64
				geo.savedF64 = &gptSavedF64Attention{
					data: make([]float64, len(saved.data)), firstRow: saved.firstRow, headCells: saved.headCells,
				}
				mhaFwd(q, k, v, want, geo)
				for i, value := range saved.data {
					if math.Float64bits(value) != math.Float64bits(geo.savedF64.data[i]) {
						t.Fatalf("saved probability[%d] = %016x, want %016x", i, math.Float64bits(value), math.Float64bits(geo.savedF64.data[i]))
					}
				}
			}
		})
	}
}
