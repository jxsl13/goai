//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/internal/bench"
	"github.com/jxsl13/goai/tensor"
)

func TestMetalRectangularAttention(t *testing.T) {
	skipNoGPU(t)
	const heads, kvHeads = 4, 2
	for _, tc := range []struct {
		sq, sk, dqk, dv, window int
		causal                  bool
	}{
		{1, 17, 192, 128, 0, true},
		{3, 137, 192, 128, 0, true},
		{3, 131, 21, 129, 35, true},
		{3, 131, 21, 129, 35, false},
	} {
		t.Run(fmt.Sprintf("%dx%d/%dx%d/window%d/causal%t", tc.sq, tc.sk, tc.dqk, tc.dv, tc.window, tc.causal), func(t *testing.T) {
			q := bench.RandF32(tensor.Shape{tc.sq, heads * tc.dqk}, 13)
			k := bench.RandF32(tensor.Shape{tc.sk, kvHeads * tc.dqk}, 17)
			v := bench.RandF32(tensor.Shape{tc.sk, kvHeads * tc.dv}, 23)
			width := max(tc.dqk, tc.dv)
			// Padding each head produces the same dot products in the square CPU reference.
			pad := func(src *tensor.Tensor, count, headWidth int) *tensor.Tensor {
				rows := src.Shape()[0]
				dst := tensor.New(tensor.F32, tensor.Shape{rows, count * width})
				for i := range rows * count {
					copy(dst.Storage().F32()[i*width:][:headWidth], src.Storage().F32()[i*headWidth:][:headWidth])
				}
				return dst
			}
			scale := float32(1 / math.Sqrt(float64(tc.dqk)))
			attrs := backend.AttnAttrs{Heads: heads, KVHeads: kvHeads, Causal: tc.causal, Window: tc.window, Scale: float64(scale) * math.Sqrt(float64(width))}
			want, err := backend.Execute(backend.NewContext().WithBackend(backend.Reference()), backend.OpMHA,
				[]*tensor.Tensor{pad(q, heads, tc.dqk), pad(k, kvHeads, tc.dqk), pad(v, kvHeads, tc.dv)}, attrs)
			if err != nil {
				t.Fatal(err)
			}
			qb, kb := profileBuffer(t, q.Storage().F32()), profileBuffer(t, k.Storage().F32())
			vb := profileBuffer(t, v.Storage().F32())
			const guard = -1234567
			output := make([]float32, tc.sq*heads*tc.dv+1)
			output[len(output)-1] = guard
			ob := profileBuffer(t, output)

			rec, err := metal.NewRecorder()
			if err != nil {
				t.Fatal(err)
			}
			defer rec.Free()
			causal := 0
			if tc.causal {
				causal = 1
			}
			if err := rec.MHARect(qb, kb, vb, ob, tc.sq, tc.sk, heads, kvHeads, tc.dqk, tc.dv, causal, tc.window, scale); err != nil {
				t.Fatal(err)
			}
			if err := rec.Finish(); err != nil {
				t.Fatal(err)
			}
			if err := ob.DownloadF32(output); err != nil {
				t.Fatal(err)
			}
			for i := range tc.sq * heads {
				for j, value := range want[0].Storage().F32()[i*width:][:tc.dv] {
					if got := output[i*tc.dv+j]; !(math.Abs(float64(got-value)) <= 2e-5) {
						t.Fatalf("head row %d component %d: Metal %g, CPU %g", i, j, got, value)
					}
				}
			}
			if output[len(output)-1] != guard {
				t.Fatal("rectangular attention wrote past its output")
			}
		})
	}
}
