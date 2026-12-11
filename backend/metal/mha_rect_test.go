//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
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

func TestMetalSharedCacheAttention(t *testing.T) {
	requireMetalProfile(t)
	if !strings.HasPrefix(metal.DeviceName(), "Apple M2") {
		t.Skip("requires Apple M2 matrix units")
	}
	var profile backend.RecorderProfile
	rec, err := (metal.Backend{}).NewDecodeProfilingRecorder(8, &profile)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()
	shared := rec.(interface {
		AttendMLALatents(q, cache, out gpudecode.Buffer, sq, sk, heads, rank, rope int, scale float32) error
	})

	// Both calls use one command buffer and reuse the score scratch.
	var checks []func()
	for _, tc := range []struct{ sq, sk, heads, rank, rope int }{
		{1, 1024, 16, 512, 64},
		{3, 137, 3, 256, 24},
	} {
		width := tc.rank + tc.rope
		queries := bench.RandF32(tensor.Shape{tc.sq, tc.heads * width}, 13)
		cache := bench.RandF32(tensor.Shape{tc.sk, width}, 17)
		values := tensor.New(tensor.F32, tensor.Shape{tc.sk, width})
		for i := range tc.sk {
			copy(values.Storage().F32()[i*width:][:tc.rank], cache.Storage().F32()[i*width:][:tc.rank])
		}
		want, err := backend.Execute(backend.NewContext().WithBackend(backend.Reference()), backend.OpMHA,
			[]*tensor.Tensor{queries, cache, values},
			backend.AttnAttrs{Heads: tc.heads, KVHeads: 1, Causal: true})
		if err != nil {
			t.Fatal(err)
		}
		const guard = -1234567
		output := make([]float32, tc.sq*tc.heads*tc.rank+1)
		output[len(output)-1] = guard
		out := profileBuffer(t, output)
		scale := float32(1 / math.Sqrt(float64(width)))
		if err := shared.AttendMLALatents(profileBuffer(t, queries.Storage().F32()),
			profileBuffer(t, cache.Storage().F32()), out, tc.sq, tc.sk, tc.heads, tc.rank, tc.rope, scale); err != nil {
			t.Fatal(err)
		}
		checks = append(checks, func() {
			if err := out.DownloadF32(output); err != nil {
				t.Fatal(err)
			}
			for i := range tc.sq * tc.heads {
				for j, value := range want[0].Storage().F32()[i*width:][:tc.rank] {
					if got := output[i*tc.rank+j]; !(math.Abs(float64(got-value)) <= 2e-5) {
						t.Fatalf("shape %+v, head row %d component %d: Metal %g, CPU %g", tc, i, j, got, value)
					}
				}
			}
			if output[len(output)-1] != guard {
				t.Fatal("shared-cache attention wrote past its output")
			}
		})
	}
	if err := rec.Finish(); err != nil {
		t.Fatal(err)
	}
	count := 0
	for _, event := range profile.Events {
		if event.Label == "mha.rect.scores" {
			count++
		}
	}
	if count != len(checks) {
		t.Fatalf("expected one score dispatch per call, got %v", profile.Events)
	}
	for _, check := range checks {
		check()
	}
}
