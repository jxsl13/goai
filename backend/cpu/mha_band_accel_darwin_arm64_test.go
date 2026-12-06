//go:build cgo && goexperiment.simd

package cpu

import (
	"fmt"
	"math"
	"sync/atomic"
	"testing"
)

func TestM2AcceleratedAttentionForwardExact(t *testing.T) {
	accelerate := mhaBandAccelerate
	if accelerate == nil {
		t.Skip("requires native M2 Accelerate")
	}
	t.Cleanup(func() { mhaBandAccelerate = accelerate })
	for _, seq := range []int{512, 1024, 2048} {
		t.Run(fmt.Sprint(seq), func(t *testing.T) {
			const heads, kvHeads, dk = 4, 2, 64
			const dm, kvDim = heads * dk, kvHeads * dk
			inputs := frozenMhaInputs(t, frozenMhaCase{seq: seq, heads: heads, kvHeads: kvHeads, dk: dk, causal: true})
			q, k, v := inputs[0].Storage().F32(), inputs[1].Storage().F32(), inputs[2].Storage().F32()
			g := mhaGeo{sq: seq, sk: seq, dm: dm, kvDM: kvDim, dk: dk, heads: heads, rep: heads / kvHeads, scale: .125, causal: true}
			got, want := make([]float32, seq*dm), make([]float32, seq*dm)

			mhaBandAccelerate = nil
			mhaFwdGemmF32(q, k, v, want, g)
			var accelerated atomic.Int64
			mhaBandAccelerate = func(a, b, out []float32, rows, inner, stride, columns int) bool {
				if !accelerate(a, b, out, rows, inner, stride, columns) {
					return false
				}
				accelerated.Add(1)
				return true
			}
			mhaFwdGemmF32(q, k, v, got, g)
			if accelerated.Load() == 0 {
				t.Fatal("no attention band used Accelerate")
			}
			for i, value := range got {
				if math.Float32bits(value) != math.Float32bits(want[i]) {
					t.Fatalf("output %d = %g, want %g", i, value, want[i])
				}
			}
		})
	}
}
