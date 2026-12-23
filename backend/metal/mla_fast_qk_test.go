//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
)

// Compare mixed tiles and the ordinary path across the dispatch boundaries.
// Query values include both exact binary16 values and full F32 significands.
func TestMetalReconstructedFastQK(t *testing.T) {
	requireMetalProfile(t)
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("M2 Pro rectangular specialization")
	}
	const heads, dk, dv = 16, 192, 128
	for _, shape := range []struct {
		rows, keys int
		fast       bool
	}{{320, 4096, false}, {321, 4095, false}, {321, 4096, true}, {511, 6143, true}, {512, 4096, true}, {513, 6145, true}, {2047, 6143, true}, {2048, 8192, true}, {2049, 8192, false}, {512, 32768, true}, {512, 32769, false}} {
		t.Run(fmt.Sprintf("%dx%d", shape.rows, shape.keys), func(t *testing.T) {
			rows, keys := shape.rows, shape.keys
			// K and V are dyadic and exactly representable in half precision.
			data := func(n int, seed uint32, scale float32) []float32 {
				x := make([]float32, n)
				for i := range x {
					seed = 1664525*seed + 1013904223
					x[i] = float32(int(seed>>23)-256) * scale
				}
				return x
			}
			q := data(rows*heads*dk, 3, 1.0/119)
			k := data(keys*heads*dk, 7, 1.0/32)
			v := data(keys*heads*dv, 11, 1.0/128)
			// Alternate tiles with half-exact leading features and tiles that
			// differ in a single component. Rotated features remain F32.
			for row := 0; row < rows; row++ {
				for head := 0; head < heads; head++ {
					start := (row*heads + head) * dk
					if head%3 != 1 {
						for i := 0; i < 128; i++ {
							q[start+i] = float32((row+17*head+i)%2047-1023) / 1024
						}
					}
					if head%3 == 2 && row%64 == 0 {
						q[start+127] = 1.00001
					}
				}
			}
			// Exercise small stored half values and products with full
			// half significands, in addition to the other dyadic operands.
			for row := 0; row < keys; row++ {
				k[(row*heads+2)*dk+1] = 1.0 / (1 << 23)
				k[(row*heads+2)*dk+2] = float32(1024+row%1024) / 1024
			}
			// Extreme query rows share a tile with ordinary queries. Head 0
			// uses zero keys so an incorrect half conversion would form Inf * 0.
			for j := 0; j < keys; j++ {
				clear(k[j*heads*dk : j*heads*dk+dk])
			}
			for d := 0; d < dk; d++ {
				q[d] *= 1e20
				q[(heads+1)*dk+d] *= 1e-5
			}
			// Nonzero half subnormals must survive the mixed product.
			for row := 0; row < rows; row++ {
				for i := 0; i < 128; i++ {
					q[(row*heads+3)*dk+i] = 1.0 / (1 << 22)
				}
			}
			for row := 0; row < keys; row++ {
				for i := 0; i < 128; i++ {
					k[(row*heads+3)*dk+i] = float32(32768 * (row%3 - 1))
				}
			}
			qb, kb, vb := profileBuffer(t, q), latentHalfCache(t, k), latentHalfCache(t, v)
			const guard = float32(-1234567)
			out := make([]float32, rows*heads*dv+1)
			out[len(out)-1] = guard
			ob := profileBuffer(t, out)
			r, e := metal.NewProfilingRecorder(8)
			if e != nil {
				t.Fatal(e)
			}
			defer r.Free()
			const scale = float32(1.0 / 24)
			if e = r.FastMHARect(qb, kb, vb, ob, rows, keys, heads, heads, dk, dv, 1, 0, scale); e != nil {
				t.Fatal(e)
			}
			if e = r.Finish(); e != nil {
				t.Fatal(e)
			}
			trace, e := r.Profile()
			if e != nil {
				t.Fatal(e)
			}
			for _, label := range []string{"mha.rect.query_precision", "mha.rect.prefill.fast_qk", "mha.rect.prefill.full_qk"} {
				used := slices.ContainsFunc(trace.Events, func(x backend.RecorderProfileEvent) bool { return x.Label == label })
				if used != shape.fast {
					t.Fatalf("%s dispatch = %t, want %t; events %v", label, used, shape.fast, trace.Events)
				}
			}
			if e = ob.DownloadF32(out); e != nil {
				t.Fatal(e)
			}
			if out[len(out)-1] != guard {
				t.Fatal("overwrote the output guard")
			}
			for _, x := range out[:len(out)-1] {
				if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
					t.Fatal("nonfinite attention output")
				}
			}
			// Both matrix instructions accumulate the same leading operands in
			// F32. Compare every output bit with ordinary rectangular attention.
			ordinary := make([]float32, len(out))
			ordinary[len(out)-1] = guard
			refBuf := profileBuffer(t, ordinary)
			ref, err := metal.NewRecorder()
			if err != nil {
				t.Fatal(err)
			}
			defer ref.Free()
			if err = ref.MHARect(qb, kb, vb, refBuf, rows, keys, heads, heads, dk, dv, 1, 0, scale); err != nil {
				t.Fatal(err)
			}
			if err = ref.Finish(); err != nil {
				t.Fatal(err)
			}
			if err = refBuf.DownloadF32(ordinary); err != nil {
				t.Fatal(err)
			}
			for i, x := range ordinary {
				if math.Float32bits(out[i]) != math.Float32bits(x) {
					t.Fatalf("output %d: precision selection %g, ordinary %g", i, out[i], x)
				}
			}
			for _, rh := range [][2]int{{0, 0}, {1, 1}, {rows / 2, 2}, {rows / 2, 3}, {rows - 1, 15}} {
				row, head := rh[0], rh[1]
				end := keys - rows + row + 1
				qr := q[(row*heads+head)*dk:][:dk]
				want := rectReferenceRow(qr, k, v, head, end, scale)
				for i, x := range want {
					got := float64(out[(row*heads+head)*dv+i])
					if delta := math.Abs(got - x); delta > 2e-5 {
						t.Fatalf("row %d head %d value %d: absolute error %g", row, head, i, delta)
					}
				}
			}
		})
	}
}

func rectReferenceRow(query, k, v []float32, head, end int, scale float32) [128]float64 {
	const heads, dk, dv = 16, 192, 128
	var mass float64
	var output [dv]float64
	for j := 0; j < end; j++ {
		kr := k[(j*heads+head)*dk:][:dk]
		vr := v[(j*heads+head)*dv:][:dv]
		var score float64
		for i, x := range query {
			score += float64(x) * float64(kr[i])
		}
		w := math.Exp(score * float64(scale))
		mass += w
		for i, x := range vr {
			output[i] += w * float64(x)
		}
	}
	for i := range output {
		output[i] /= mass
	}
	return output
}
