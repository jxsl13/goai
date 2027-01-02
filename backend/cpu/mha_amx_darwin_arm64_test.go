//go:build !goexperiment.simd

package cpu

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestScaleAMXAttentionScoresBits(t *testing.T) {
	for _, n := range []int{0, 1, 7, 8, 9, 129} {
		for _, zeros := range []bool{false, true} {
			got, a, b, c := make([]float64, n), make([]float64, n), make([]float64, n), make([]float64, n)
			want := make([]float64, n)
			for i := range got {
				if zeros {
					if i == 0 {
						got[i] = math.Copysign(0, -1)
						a[i], b[i], c[i] = got[i], got[i], got[i]
					}
				} else {
					got[i], a[i] = float64(i%13)-8, float64(i%5)/9
					b[i], c[i] = float64(i%11)/3, float64(i%7)-6
				}
				want[i] = (got[i] + a[i]) + (b[i] + c[i])
			}
			const scale = 0.137
			wantPeak := scaleAttentionScores(want, scale)
			if peak := scaleAMXAttentionScores(got, a, b, c, scale); math.Float64bits(peak) != math.Float64bits(wantPeak) {
				t.Fatalf("length %d zeros %t: peak %x, want %x", n, zeros, math.Float64bits(peak), math.Float64bits(wantPeak))
			}
			for i, value := range want {
				if math.Float64bits(got[i]) != math.Float64bits(value) {
					t.Fatalf("length %d zeros %t index %d: score %x, want %x", n, zeros, i, math.Float64bits(got[i]), math.Float64bits(value))
				}
			}
		}
	}
}

func TestFloat32AMXAttentionMatchesNEONBits(t *testing.T) {
	if mhaForwardF32AMX == nil {
		t.Skip("physical M2 AMX is unavailable")
	}
	rng := rand.New(rand.NewPCG(1734, 1770))
	input := func(size int) []float32 {
		values := make([]float32, size)
		for i := range values {
			values[i] = rng.Float32() - 0.5
		}
		values[0] = math.Float32frombits(0x80000000)
		values[1] = math.SmallestNonzeroFloat32
		return values
	}
	for _, shape := range []struct {
		name   string
		sq, sk int
		causal bool
	}{
		{"short causal", 128, 128, true},
		{"causal suffix", 192, 224, true},
		{"full attention", 256, 256, false},
		{"long paired reference", 512, 512, true},
	} {
		t.Run(shape.name, func(t *testing.T) {
			const heads, kvHeads, dim = 32, 4, 64
			geo := mhaGeo{sq: shape.sq, sk: shape.sk, dk: dim, dm: heads * dim,
				kvDM: kvHeads * dim, heads: heads, rep: heads / kvHeads,
				off: shape.sk - shape.sq, causal: shape.causal, scale: 0.125}
			q, k, v := input(geo.sq*geo.dm), input(geo.sk*geo.kvDM), input(geo.sk*geo.kvDM)
			want, got := make([]float32, len(q)), make([]float32, len(q))
			if !mhaForwardF32Native(q, k, v, want, geo) || !mhaForwardF32AMX(q, k, v, got, geo) {
				t.Fatal("expected both native attention paths")
			}
			for i, value := range want {
				if math.Float32bits(got[i]) != math.Float32bits(value) {
					t.Fatalf("output %d: got %08x, want %08x", i, math.Float32bits(got[i]), math.Float32bits(value))
				}
			}
			v[0] = math.Float32frombits(0x7f800001)
			if mhaForwardF32AMX(q, k, v, got, geo) {
				t.Fatal("accepted non-finite value input")
			}
		})
	}
}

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
		{name: "short causal grouped", sk: 128, rep: 2, causal: true, saved: true},
		{name: "causal grouped", sk: sq, rep: 2, causal: true, saved: true},
		{name: "causal offset", sk: 288, rep: 1, causal: true},
		{name: "noncausal grouped", sk: 288, rep: 2},
		{name: "window fallback", sk: sq, rep: 1, causal: true, window: 16},
		{name: "ragged key tiles fallback", sk: 287, rep: 1, causal: true},
		{name: "NaN fallback", sk: sq, rep: 1, causal: true, exception: math.Float64frombits(0x7ff8000000000034)},
		{name: "large finite fallback", sk: sq, rep: 1, causal: true, exception: math.MaxFloat64},
	} {
		t.Run(scenario.name, func(t *testing.T) {
			sq := min(sq, scenario.sk)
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
