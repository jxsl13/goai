//go:build !goexperiment.simd

package cpu

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestPortableARM64AttentionForwardMatchesScalar(t *testing.T) {
	const sq, sk, heads, rep = 131, 169, 4, 2
	for _, scenario := range []struct {
		name   string
		dk     int
		causal bool
		window int
	}{
		{name: "causal offset", dk: 32, causal: true},
		{name: "sliding window", dk: 64, causal: true, window: 29},
		{name: "noncausal", dk: 96},
	} {
		t.Run(scenario.name, func(t *testing.T) {
			geo := mhaGeo{
				sq: sq, sk: sk, dm: heads * scenario.dk, kvDM: heads / rep * scenario.dk,
				dk: scenario.dk, heads: heads, rep: rep, scale: 1 / math.Sqrt(float64(scenario.dk)),
				causal: scenario.causal, off: sk - sq, window: scenario.window,
			}
			rng := rand.New(rand.NewPCG(17, 43))
			input := func(size int) []float32 {
				data := make([]float32, size)
				for i := range data {
					data[i] = rng.Float32() - 0.5
				}
				data[0] = math.Float32frombits(0x80000000)
				data[1] = math.SmallestNonzeroFloat32
				return data
			}
			q, k, v := input(sq*geo.dm), input(sk*geo.kvDM), input(sk*geo.kvDM)
			want, got := make([]float32, len(q)), make([]float32, len(q))
			mhaFwd(q, k, v, want, geo)
			if !mhaForwardF32Native(q, k, v, got, geo) {
				t.Fatal("declined a normal forward attention fixture")
			}
			for i, value := range got {
				if math.Float32bits(value) != math.Float32bits(want[i]) {
					t.Fatalf("output[%d] = %08x, want %08x", i, math.Float32bits(value), math.Float32bits(want[i]))
				}
			}
			v[0] = math.Float32frombits(0x7fc00042)
			if mhaForwardF32Native(q, k, v, got, geo) {
				t.Fatal("accepted a nonfinite value input")
			}
		})
	}
}
