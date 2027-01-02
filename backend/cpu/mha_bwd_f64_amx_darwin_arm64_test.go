//go:build !goexperiment.simd

package cpu

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestFloat64AMXAttentionBackwardMatchesNEON(t *testing.T) {
	if mhaBackwardF64AMX == nil {
		t.Skip("physical M2 AMX is unavailable")
	}
	const seq, width, heads = 256, 32, 4
	for _, scenario := range []struct {
		name      string
		causal    bool
		first     int
		rep       int
		window    int
		exception float64
	}{
		{name: "causal", causal: true, first: seq, rep: 1},
		{name: "partial saved rows", causal: true, first: 197, rep: 1},
		{name: "all saved rows", causal: true, rep: 1},
		{name: "noncausal", first: seq, rep: 1},
		{name: "grouped", causal: true, first: seq, rep: 2},
		{name: "grouped saved", causal: true, first: 73, rep: 2},
		{name: "multi-query full", first: seq, rep: 4},
		{name: "window fallback", causal: true, first: seq, rep: 1, window: 31},
		{name: "exceptional input fallback", causal: true, first: seq, rep: 1, exception: math.NaN()},
	} {
		t.Run(scenario.name, func(t *testing.T) {
			geo := mhaGeo{
				sq: seq, sk: seq, dm: heads * width, dk: width, kvDM: heads / scenario.rep * width,
				heads: heads, rep: scenario.rep, scale: 0.125, causal: scenario.causal, window: scenario.window,
			}
			rng := rand.New(rand.NewPCG(4, 55))
			input := func(n int) []float64 {
				values := make([]float64, n)
				for i := range values {
					values[i] = rng.Float64() - 0.5
				}
				return values
			}
			q, k, v, g := input(seq*geo.dm), input(seq*geo.kvDM), input(seq*geo.kvDM), input(seq*geo.dm)
			for i := range seq {
				k[i*geo.kvDM+3] = float64(i%7-3) * math.SmallestNonzeroFloat64
				q[i*geo.dm+5] = float64(i%11-5) * math.SmallestNonzeroFloat64
				v[i*geo.kvDM+6] = float64(i%7-3) * math.SmallestNonzeroFloat64
				g[i*geo.dm+8] = float64(i%9-4) * math.SmallestNonzeroFloat64
			}
			q[0] = math.Copysign(0, -1)
			if scenario.exception != 0 {
				g[0] = scenario.exception
			}
			want := [3][]float64{make([]float64, len(q)), make([]float64, len(k)), make([]float64, len(v))}
			mhaBwd(q, k, v, g, want[0], want[1], want[2], geo)
			if scenario.first < seq {
				cells := mhaCausalRowOffset(seq) - mhaCausalRowOffset(scenario.first)
				geo.savedF64 = &gptSavedF64Attention{
					data: make([]float64, heads*cells), firstRow: scenario.first, headCells: cells,
				}
				mhaFwd(q, k, v, make([]float64, len(q)), geo)
			}
			got := [3][]float64{make([]float64, len(q)), make([]float64, len(k)), make([]float64, len(v))}
			used := mhaBackwardF64AMX(q, k, v, g, got[0], got[1], got[2], geo)
			if used != (scenario.window == 0 && scenario.exception == 0) {
				t.Fatalf("AMX selected = %t", used)
			}
			if !used {
				return
			}
			for n, name := range []string{"dQ", "dK", "dV"} {
				for i, value := range got[n] {
					if math.Float64bits(value) != math.Float64bits(want[n][i]) {
						t.Fatalf("%s[%d] = %016x, want %016x", name, i, math.Float64bits(value), math.Float64bits(want[n][i]))
					}
				}
			}
		})
	}
}

// Compare before half rounding so an incorrect intermediate store or a
// reassociated shared gradient cannot hide behind the conversion.
func TestHalfMHAHeadAccumulation(t *testing.T) {
	if halfMHAHead == nil {
		t.Skip("physical M2 AMX is unavailable")
	}
	const seq, width = 128, 64
	rng := rand.New(rand.NewPCG(73, 119))
	input := func() []float64 {
		x := make([]float64, seq*width)
		for i := range x {
			x[i] = float64(rng.IntN(251)-125) / 128
		}
		return x
	}
	for _, causal := range []bool{false, true} {
		geo := mhaGeo{sq: seq, sk: seq, dm: width, dk: width, kvDM: width, heads: 1, rep: 1, scale: 0.125, causal: causal}
		k, v := input(), input()
		scratch := mhaBwdScratch{a: make([]float64, seq), dA: make([]float64, seq), dqRow: make([]float64, width)}
		var got, want [3][]float64
		for i := range got {
			got[i] = make([]float64, seq*width)
			want[i] = make([]float64, seq*width)
		}
		for h := range 4 {
			q, g := input(), input()
			kernels := mhaSelectBackwardKernels(q, k, v, g, geo)
			mhaBwdHead(q, k, v, g, want[0], want[1], want[2], &scratch, geo, 0, false, kernels)
			if !halfMHAHead(q, k, v, g, got[0], got[1], got[2], geo, h != 0) {
				t.Fatal("eligible head fell back")
			}
			for n := range got {
				for i, x := range got[n] {
					if math.Float64bits(x) != math.Float64bits(want[n][i]) {
						t.Fatalf("causal=%v head=%d gradient %d[%d] got %g want %g", causal, h, n, i, x, want[n][i])
					}
				}
			}
		}
	}
}
