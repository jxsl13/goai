//go:build cgo && goexperiment.simd

package cpu

import (
	"fmt"
	"math"
	"sync/atomic"
	"testing"

	"github.com/jxsl13/goai/backend"
)

func TestM2AcceleratedAttentionForwardExact(t *testing.T) {
	accelerate := mhaBandAccelerate
	if accelerate == nil {
		t.Skip("requires native M2 Accelerate")
	}
	view, score := mhaBandAccelerateView, mhaBandScore
	t.Cleanup(func() {
		mhaBandAccelerate = accelerate
		mhaBandAccelerateView = view
		mhaBandScore = score
	})
	for _, shape := range [][2]int{
		{512, 512}, {1024, 1024}, {1537, 1537}, {2048, 2048},
		{3072, 3072}, {4095, 4095}, {4096, 4096}, {512, 4096}, {1023, 3072}, {512, 8192},
	} {
		sq, sk := shape[0], shape[1]
		t.Run(fmt.Sprintf("%dx%d", sq, sk), func(t *testing.T) {
			const heads, kvHeads, dk = 4, 2, 64
			const dm, kvDim = heads * dk, kvHeads * dk
			inputs := frozenMhaInputs(t, frozenMhaCase{seq: sk, heads: heads, kvHeads: kvHeads, dk: dk, causal: true})
			q := inputs[0].Storage().F32()[:sq*dm]
			k, v := inputs[1].Storage().F32(), inputs[2].Storage().F32()
			g := mhaGeo{sq: sq, sk: sk, dm: dm, kvDM: kvDim, dk: dk, heads: heads, rep: heads / kvHeads, off: sk - sq, scale: .125, causal: true}
			got, want := make([]float32, sq*dm), make([]float32, sq*dm)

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
			var compact atomic.Int64
			mhaBandScore = func(q, kt, out []float32, rows, inner, columns, lda, ldb, ldc, firstLive int) ([mhaBwdBandRows]float32, bool) {
				maxes, ok := score(q, kt, out, rows, inner, columns, lda, ldb, ldc, firstLive)
				if !ok {
					return maxes, false
				}
				accelerated.Add(1)
				if lda == dm && ldb == sk && ldc == columns && columns < sk {
					compact.Add(1)
				}
				return maxes, true
			}
			mhaBandAccelerateView = func(a, b, out []float32, rows, inner, columns, lda, ldb, ldc int, transposeA bool) bool {
				if !view(a, b, out, rows, inner, columns, lda, ldb, ldc, transposeA) {
					return false
				}
				accelerated.Add(1)
				if lda == dm && ldb == sk && ldc == columns && columns < sk {
					compact.Add(1)
				}
				return true
			}
			mhaFwdGemmF32(q, k, v, got, g)
			if sq == 4096 && sk == 4096 && compact.Load() == 0 {
				t.Fatal("no causal band wrote scores into a compact view")
			}
			if accelerated.Load() == 0 {
				t.Fatal("no attention band used Accelerate")
			}
			check := func() {
				t.Helper()
				for i, value := range got {
					if math.Float32bits(value) != math.Float32bits(want[i]) {
						t.Fatalf("output %d = %g, want %g", i, value, want[i])
					}
				}
			}
			check()
			if sq == 4096 && sk == 4096 {
				var rejected atomic.Int64
				mhaBandAccelerateView = func(a, b, out []float32, rows, inner, columns, lda, ldb, ldc int, transposeA bool) bool {
					if columns == dk && ldc == dm {
						// Simulate a rejected product that already wrote this head.
						for r := range rows {
							out[r*ldc] = float32(math.NaN())
						}
						rejected.Add(1)
						return false
					}
					return view(a, b, out, rows, inner, columns, lda, ldb, ldc, transposeA)
				}
				mhaFwdGemmF32(q, k, v, got, g)
				if rejected.Load() == 0 {
					t.Fatal("no compact output product was rejected")
				}
				check()
			}
		})
	}
}

func TestM2AttentionBandWritesOnlyHeadColumns(t *testing.T) {
	if mhaBandAccelerateView == nil {
		t.Skip("requires native M2 Accelerate")
	}
	const rows, inner, width, stride, offset = 128, 256, 64, 512, 64
	a, b := make([]float32, rows*inner), make([]float32, inner*width)
	for i := range a {
		a[i] = float32(i%17+1) / 32
	}
	for i := range b {
		b[i] = float32(i%29+1) / 64
	}
	want := make([]float32, rows*width)
	gemmF32Rows(a, b, want, 0, rows, inner, width)

	const guard = -321
	got := make([]float32, rows*stride)
	for i := range got {
		got[i] = guard
	}
	if !mhaBandAccelerateView(a, b, got[offset:], rows, inner, width, inner, width, stride, false) {
		t.Fatal("Accelerate rejected finite, normal products")
	}
	for i, value := range got {
		column := i % stride
		expected := float32(guard)
		if column >= offset && column < offset+width {
			expected = want[(i/stride)*width+column-offset]
		}
		if math.Float32bits(value) != math.Float32bits(expected) {
			t.Fatalf("output %d = %g, want %g", i, value, expected)
		}
	}
}

func TestM2CompactAttentionBackwardKeepsNonfiniteKeys(t *testing.T) {
	view := mhaBandAccelerateView
	if view == nil {
		t.Skip("requires native M2 Accelerate")
	}
	t.Cleanup(func() { mhaBandAccelerateView = view })
	const seq, dk = 4096, 64
	inputs := frozenMhaInputs(t, frozenMhaCase{seq: seq, heads: 1, kvHeads: 1, dk: dk, causal: true})
	// Early query bands see this key only in the full dQ contraction.
	inputs[1].Storage().F32()[(seq-1)*dk] = float32(math.NaN())
	ctx := backend.NewContext().WithBackend(std)
	attrs := backend.AttnAttrs{Heads: 1, Causal: true}
	mhaBandAccelerateView = nil
	want, err := backend.Execute(ctx, backend.OpMHABackward, inputs, attrs)
	if err != nil {
		t.Fatal(err)
	}
	if !math.IsNaN(float64(want[0].Storage().F32()[0])) {
		t.Fatal("fixture did not exercise a nonfinite key in an omitted suffix")
	}
	mhaBandAccelerateView = view
	got, err := backend.Execute(ctx, backend.OpMHABackward, inputs, attrs)
	if err != nil {
		t.Fatal(err)
	}
	for i, name := range []string{"dQ", "dK", "dV"} {
		frozenMhaCompareGradient(t, name, got[i], want[i])
	}
}

func TestM2ScoreMaxChecksMaskedOutputs(t *testing.T) {
	if mhaBandScore == nil {
		t.Skip("requires native Accelerate")
	}
	const rows, columns, stride, firstLive = 2, 16, 20, 9
	q := []float32{1, 2}
	kt := []float32{-2, 1, -3, 2, -4, 3, -5, 1, -6, 4, 20, 20, 20, 20, 20, 20}
	scores := make([]float32, rows*stride)
	maxima, ok := mhaBandScore(q, kt, scores, rows, 1, columns, 1, columns, stride, firstLive)
	if !ok {
		t.Fatal("declined a normal score band")
	}
	if maxima[0] != 3 || maxima[1] != 8 {
		t.Fatalf("causal maxima = %v, want [3 8]", maxima[:rows])
	}
	kt[columns-1] = 0
	if _, ok := mhaBandScore(q, kt, scores, rows, 1, columns, 1, columns, stride, firstLive); ok {
		t.Fatal("accepted a nonnormal score in the written masked suffix")
	}
}

func TestM2FusedSoftmaxMatchesSeparateScaling(t *testing.T) {
	const rows, stride, firstLive = 7, 320, 257
	for _, scale := range []float32{0.125, 0.0731, math.SmallestNonzeroFloat32} {
		scores := make([]float32, rows*stride)
		maxes := make([]float32, rows)
		for r := range rows {
			row := scores[r*stride:][:stride]
			for i := range row {
				row[i] = float32((i*71+r*17)%137-69) / 31
				if scale == math.SmallestNonzeroFloat32 {
					row[i] *= 0.125
				}
			}
			maxes[r] = rowMaxF32(row[:firstLive+r])
		}
		want := append([]float32(nil), scores...)
		mhaSoftmaxBandF32(want, mhaGeo{sk: stride, causal: true, scale: float64(scale)}, 0, firstLive-1, rows)
		mhaNormalizeScoredRows(scores, maxes, stride, firstLive, scale)
		for i, value := range scores {
			if math.Float32bits(value) != math.Float32bits(want[i]) {
				t.Fatalf("scale %g, element %d = %g, want %g", scale, i, value, want[i])
			}
		}
	}
}
