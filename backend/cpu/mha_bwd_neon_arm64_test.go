//go:build !goexperiment.simd

package cpu

import (
	"math"
	"math/rand/v2"
	"sync/atomic"
	"testing"
)

func TestPortableARM64AttentionBackwardMatchesScalar(t *testing.T) {
	native := mhaBackwardF32Vector
	t.Cleanup(func() { mhaBackwardF32Vector = native })
	const heads, rep, dk = 4, 2, 36
	for _, scenario := range []struct {
		name      string
		seq       int
		causal    bool
		window    int
		nonfinite bool
	}{
		{name: "causal tail", seq: 129, causal: true},
		{name: "sliding window", seq: 257, causal: true, window: 11},
		{name: "noncausal", seq: 128},
		{name: "nonfinite replay", seq: 129, causal: true, nonfinite: true},
	} {
		t.Run(scenario.name, func(t *testing.T) {
			geo := mhaGeo{
				sq: scenario.seq, sk: scenario.seq, dm: heads * dk, kvDM: heads / rep * dk,
				dk: dk, heads: heads, rep: rep, scale: 1.0 / 6,
				causal: scenario.causal, window: scenario.window,
			}
			rng := rand.New(rand.NewPCG(19, 39))
			input := func(size int) []float32 {
				data := make([]float32, size)
				for i := range data {
					data[i] = rng.Float32() - 0.5
				}
				data[0] = math.Float32frombits(0x80000000)
				data[1] = math.SmallestNonzeroFloat32
				return data
			}
			q, g := input(geo.sq*geo.dm), input(geo.sq*geo.dm)
			k, v := input(geo.sq*geo.kvDM), input(geo.sq*geo.kvDM)
			if scenario.nonfinite {
				k[3] = math.Float32frombits(0x7fc01234)
			}
			run := func() [3][]float32 {
				dq, dk, dv := make([]float32, len(q)), make([]float32, len(k)), make([]float32, len(v))
				mhaBwd(q, k, v, g, dq, dk, dv, geo)
				return [3][]float32{dq, dk, dv}
			}
			mhaBackwardF32Vector = nil
			want := run()
			checked := *native
			var calls atomic.Int64
			checked.scores = func(q, k *float32, scores *float64, dk, stride, count int) {
				calls.Add(1)
				native.scores(q, k, scores, dk, stride, count)
			}
			mhaBackwardF32Vector = &checked
			got := run()
			if (calls.Load() == 0) != scenario.nonfinite {
				t.Fatalf("native score calls = %d with nonfinite input = %v", calls.Load(), scenario.nonfinite)
			}
			for index, name := range []string{"dQ", "dK", "dV"} {
				for i, value := range got[index] {
					if math.Float32bits(value) != math.Float32bits(want[index][i]) {
						t.Fatalf("%s[%d] = %08x, want %08x", name, i, math.Float32bits(value), math.Float32bits(want[index][i]))
					}
				}
			}
		})
	}
}
