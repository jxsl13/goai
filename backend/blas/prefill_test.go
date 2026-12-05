//go:build blas && cgo && goexperiment.simd && (linux || (darwin && arm64))

package blas

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestPrefillAttention(t *testing.T) {
	native, _ := backend.Get(backend.BLAS)
	ctx := backend.NewContext().WithBackend(native)
	for _, tc := range []struct {
		batch, queries, keys, heads, kv, dim int
		causal                               bool
		scale                                float64
	}{
		{1, 32, 32, 1, 1, 7, false, 1}, {2, 49, 133, 6, 2, 9, true, -.8},
		{1, 139, 145, 4, 1, 17, true, 1.3}, {2, 129, 160, 2, 2, 11, false, .25},
	} {
		t.Run(fmt.Sprint(tc), func(t *testing.T) {
			makeInput := func(rows, width, seed, pad int) *tensor.Tensor {
				base := tensor.New(tensor.F32, tensor.Shape{rows + 2, width + pad})
				for i := range base.Storage().F32() {
					base.Storage().F32()[i] = float32(math.NaN())
				}
				view, err := base.Slice(0, 1, rows+1)
				if err != nil {
					t.Fatal(err)
				}
				view, err = view.Slice(1, 1, width+1)
				if err != nil {
					t.Fatal(err)
				}
				for r := range rows {
					for j := range width {
						view.SetF64(math.Sin(float64(1+r*17+j*31+seed)), r, j)
					}
				}
				return view
			}
			q := makeInput(tc.batch*tc.queries, tc.heads*tc.dim, 3, 7)
			k := makeInput(tc.batch*tc.keys, tc.kv*tc.dim, 7, 5)
			v := makeInput(tc.batch*tc.keys, tc.kv*tc.dim, 13, 9)
			at := backend.AttnAttrs{Heads: tc.heads, KVHeads: tc.kv, Batch: tc.batch, Causal: tc.causal, Scale: tc.scale}
			inputs := []*tensor.Tensor{q, k, v}
			got := prefillAttention(ctx, inputs, at)
			if got == nil {
				t.Fatal("native attention declined finite strided inputs")
			}
			for b := range tc.batch {
				for i := range tc.queries {
					for h := range tc.heads {
						keys := tc.keys
						if tc.causal {
							keys = tc.keys - tc.queries + i + 1
						}
						scores := make([]float64, keys)
						kv := (h / (tc.heads / tc.kv)) * tc.dim
						for j := range scores {
							for d := range tc.dim {
								scores[j] += q.AtF64(b*tc.queries+i, h*tc.dim+d) * k.AtF64(b*tc.keys+j, kv+d)
							}
							scores[j] *= tc.scale / math.Sqrt(float64(tc.dim))
						}
						var sum float64
						for j := range scores {
							scores[j] = math.Exp(scores[j])
							sum += scores[j]
						}
						for d := range tc.dim {
							var want float64
							for j, p := range scores {
								want += p / sum * v.AtF64(b*tc.keys+j, kv+d)
							}
							diff := math.Abs(got.AtF64(b*tc.queries+i, h*tc.dim+d) - want)
							if !(diff < 3e-6) {
								t.Fatalf("batch %d row %d head %d feature %d difference %g", b, i, h, d, diff)
							}
						}
					}
				}
			}
		})
	}
}

func TestPrefillAttentionFallback(t *testing.T) {
	native, _ := backend.Get(backend.BLAS)
	ctx := backend.NewContext().WithBackend(native)
	q, k, v := tensor.New(tensor.F32, tensor.Shape{32, 8}), tensor.New(tensor.F32, tensor.Shape{32, 8}), tensor.New(tensor.F32, tensor.Shape{32, 8})
	in := []*tensor.Tensor{q, k, v}
	for _, a := range []backend.AttnAttrs{{Window: 5}, {ALiBi: true}, {Heads: 3}, {Scale: math.Inf(1)}, {Batch: 3}} {
		if prefillAttention(ctx, in, a) != nil {
			t.Fatalf("accepted unsupported attributes %+v", a)
		}
	}
	for _, matrix := range in {
		for _, bad := range []float32{float32(math.NaN()), float32(math.Inf(-1))} {
			matrix.Storage().F32()[0] = bad
			if prefillAttention(ctx, in, backend.AttnAttrs{}) != nil {
				t.Fatal("accepted nonfinite input")
			}
		}
		matrix.Storage().F32()[0] = 0
	}
	k.Storage().F32()[0], q.Storage().F32()[0] = math.MaxFloat32, math.MaxFloat32
	if prefillAttention(ctx, in, backend.AttnAttrs{}) != nil {
		t.Fatal("accepted a score that overflows float32")
	}
}
