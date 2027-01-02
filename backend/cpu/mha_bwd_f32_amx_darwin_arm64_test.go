//go:build !goexperiment.simd

package cpu

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestFloat32AMXAttentionBackwardMatchesNEON(t *testing.T) {
	if mhaBackwardF32AMX == nil {
		t.Skip("physical M2 AMX is unavailable")
	}
	for _, shape := range []struct {
		name        string
		seq, width  int
		causal      bool
		rep, window int
		nonfinite   bool
	}{
		{name: "causal", seq: 256, width: 32, causal: true, rep: 1},
		{name: "noncausal", seq: 288, width: 64, rep: 1},
		{name: "grouped", seq: 256, width: 32, causal: true, rep: 2},
		{name: "grouped causal scores", seq: 256, width: 64, causal: true, rep: 2},
		{name: "multi-query causal scores", seq: 512, width: 128, causal: true, rep: 4},
		{name: "multi-query", seq: 128, width: 64, rep: 4},
		{name: "grouped full", seq: 512, width: 32, rep: 2},
		{name: "long sequence fallback", seq: 1024, width: 32, causal: true, rep: 1},
		{name: "window fallback", seq: 256, width: 32, causal: true, rep: 1, window: 31},
		{name: "nonfinite fallback", seq: 256, width: 32, causal: true, rep: 1, nonfinite: true},
	} {
		t.Run(shape.name, func(t *testing.T) {
			const heads = 4
			seq, width := shape.seq, shape.width
			geo := mhaGeo{
				sq: seq, sk: seq, dm: heads * width, dk: width, kvDM: heads / shape.rep * width,
				heads: heads, rep: shape.rep, scale: 0.125, causal: shape.causal, window: shape.window,
			}
			rng := rand.New(rand.NewPCG(4, 55))
			input := func(n int) []float32 {
				values := make([]float32, n)
				for i := range values {
					values[i] = rng.Float32() - 0.5
				}
				for i := 1; i < n; i += width {
					values[i] = math.SmallestNonzeroFloat32
					values[i-1] = math.Float32frombits(0x80000000)
				}
				return values
			}
			q, k, v, g := input(seq*geo.dm), input(seq*geo.kvDM), input(seq*geo.kvDM), input(seq*geo.dm)
			if shape.nonfinite {
				g[0] = float32(math.Inf(1))
			}
			got := [3][]float32{make([]float32, len(q)), make([]float32, len(k)), make([]float32, len(v))}
			used := mhaBackwardF32AMX(q, k, v, g, got[0], got[1], got[2], geo)
			if used != (seq <= 512 && shape.window == 0 && !shape.nonfinite) {
				t.Fatalf("AMX selected = %t", used)
			}
			if !used {
				return
			}
			want := [3][]float32{make([]float32, len(q)), make([]float32, len(k)), make([]float32, len(v))}
			mhaBwd(q, k, v, g, want[0], want[1], want[2], geo)
			for n, name := range []string{"dQ", "dK", "dV"} {
				for i, value := range got[n] {
					if math.Float32bits(value) != math.Float32bits(want[n][i]) {
						t.Fatalf("%s[%d] = %08x, want %08x", name, i, math.Float32bits(value), math.Float32bits(want[n][i]))
					}
				}
			}
		})
	}
}
