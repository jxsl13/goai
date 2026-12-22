//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/internal/bench"
	"github.com/jxsl13/goai/tensor"
)

func TestMetalShortOrderedPrefill(t *testing.T) {
	checkMetalOrderedPrefill(t, 511, [][2]int{
		{9, 9}, {31, 31}, {16, 32}, {16, 33}, {16, 64}, {16, 65},
		{31, 96}, {31, 97}, {9, 511}, {31, 511},
	})
}

func TestMetalLongOrderedPrefill(t *testing.T) {
	checkMetalOrderedPrefill(t, 73728, [][2]int{{9, 65537}, {31, 65537}, {31, 65567}, {9, 73728}})
}

// Separate K and V storage selects the original rectangular kernel. Copy the
// value columns from the same rounded cache so both paths see identical data.
func checkMetalOrderedPrefill(t *testing.T, maxKeys int, shapes [][2]int) {
	t.Helper()
	requireMetalProfile(t)
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro compact latent prefill")
	}
	const rank, width = 512, 576
	source := profileBuffer(t, bench.RandF32(tensor.Shape{maxKeys, width}, 2366).Storage().F32())
	cache, err := metal.NewDeviceBufferF16Zeros(maxKeys * width)
	if err != nil {
		t.Fatal(err)
	}
	defer cache.Release()
	values, err := metal.NewDeviceBufferF16Zeros(maxKeys * rank)
	if err != nil {
		t.Fatal(err)
	}
	defer values.Release()
	copyRec, err := metal.NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer copyRec.Free()
	if err := copyRec.CopyF32ToF16(source, 0, cache, 0, maxKeys*width); err != nil {
		t.Fatal(err)
	}
	if err := copyRec.Copy2DF32ToF16(source, 0, width, values, 0, rank, maxKeys, rank); err != nil {
		t.Fatal(err)
	}
	if err := copyRec.Finish(); err != nil {
		t.Fatal(err)
	}
	checkOrderedPrefillOutputs(t, cache, values, shapes)
}

func TestMetalFloatOrderedPrefill(t *testing.T) {
	requireMetalProfile(t)
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro compact latent prefill")
	}
	const keys, rank, width = 37450, 512, 576
	data := bench.RandF32(tensor.Shape{keys, width}, 2320).Storage().F32()
	cache := profileBuffer(t, data)
	// Pack an independent value plane for the rectangular oracle.
	for row := range keys {
		copy(data[row*rank:][:rank], data[row*width:][:rank])
	}
	values := profileBuffer(t, data[:keys*rank])
	checkOrderedPrefillOutputs(t, cache, values, [][2]int{
		{9, 9}, {31, 31}, {16, 96}, {31, 511}, {9, 512},
		{9, 8192}, {9, 8193}, {31, 16384}, {32, 16385},
		{8, 32769}, {7, 37450},
	})
}

func checkOrderedPrefillOutputs(t *testing.T, cache, values *metal.DeviceBuffer, shapes [][2]int) {
	t.Helper()
	const heads, rank, width = 16, 512, 576
	for _, shape := range shapes {
		rows, keys := shape[0], shape[1]
		t.Run(fmt.Sprintf("%dx%d", rows, keys), func(t *testing.T) {
			q := profileBuffer(t, bench.RandF32(tensor.Shape{rows * heads, width}, 17).Storage().F32())
			n := rows * heads * rank
			const guard = -12345.5
			output := make([]float32, n+1)
			output[n] = guard
			out := profileBuffer(t, output)
			const scale = 1.0 / 24
			ref, err := metal.NewRecorder()
			if err != nil {
				t.Fatal(err)
			}
			defer ref.Free()
			if err := ref.MHARect(q, cache, values, out, rows, keys, heads, 1, width, rank, 1, 0, scale); err != nil {
				t.Fatal(err)
			}
			if err := ref.Finish(); err != nil {
				t.Fatal(err)
			}
			want := make([]float32, n+1)
			if err := out.DownloadF32(want); err != nil {
				t.Fatal(err)
			}
			for i := range n {
				output[i] = float32(math.NaN())
			}
			if err := out.UploadF32(output); err != nil {
				t.Fatal(err)
			}
			var prof backend.RecorderProfile
			rec, err := (metal.Backend{}).NewDecodeProfilingRecorder(128, &prof)
			if err != nil {
				t.Fatal(err)
			}
			defer rec.Free()
			// A second pass must replace all partials left in the recorder's scratch.
			for _, factor := range []float32{-scale, scale} {
				if err := rec.(latentAttention).AttendMLALatents(q, cache, out, rows, keys, heads, rank, width-rank, factor); err != nil {
					t.Fatal(err)
				}
			}
			if err := rec.Finish(); err != nil {
				t.Fatal(err)
			}
			labels := [...]string{"mha.rect.ordered.scores", "mha.rect.ordered.softmax", "mha.rect.ordered.values"}
			if len(prof.Events) == 0 || len(prof.Events)%len(labels) != 0 || prof.OmittedOverflow != 0 || prof.OmittedMPS != 0 {
				t.Fatalf("unexpected ordered prefill profile: %+v", prof)
			}
			for i, event := range prof.Events {
				if event.Label != labels[i%len(labels)] {
					t.Fatalf("dispatch %d = %q", i, event.Label)
				}
			}
			if err := out.DownloadF32(output); err != nil {
				t.Fatal(err)
			}
			for i, v := range output[:n] {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || math.Float32bits(v) != math.Float32bits(want[i]) {
					t.Fatalf("component %d: got %g, rectangular %g", i, v, want[i])
				}
			}
			if output[n] != guard {
				t.Fatal("overwrote output guard")
			}
		})
	}
}

// In the exact path above 65,536 keys, removing alignment rows keeps the
// visible interval and reduction order for every real query.
func TestOrderedMLAUnpaddedTail(t *testing.T) {
	checkMLAUnpaddedTail(t, [][3]int{{9, 65537, 0}, {17, 65551, 0}, {31, 65567, 0}, {9, 131073, 0}})
}

func TestFullKeyMLAUnpaddedTail(t *testing.T) {
	requireMetalProfile(t)
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro")
	}
	r, err := (metal.Backend{}).NewDecodeRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	native := r.(interface{ NativeMLAFullKeys(int, int) bool })
	for _, tc := range []struct {
		rows, keys int
		want       bool
	}{
		{9, 8192, false}, {9, 8193, true}, {8, 8209, false}, {9, 8201, true},
		{9, 8202, false}, {32, 24577, true}, {33, 24577, false},
		{17, 34815, false}, {17, 34816, true}, {17, 65536, true}, {17, 65537, false},
	} {
		if got := native.NativeMLAFullKeys(tc.rows, tc.keys); got != tc.want {
			t.Fatalf("%d keys: native products %t, want %t", tc.keys, got, tc.want)
		}
	}
	checkMLAUnpaddedTail(t, [][3]int{{9, 8193, 0}, {17, 24593, 32}, {32, 32769, 0}, {9, 34817, 0}, {17, 40977, 12}, {31, 49155, 32}, {9, 65521, 8}, {17, 65534, 32}})
}

func checkMLAUnpaddedTail(t *testing.T, shapes [][3]int) {
	requireMetalProfile(t)
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro")
	}
	const h, rank, rope = 16, 512, 64
	const width = rank + rope
	for _, tc := range shapes {
		rows, keys, scoreRows := tc[0], tc[1], tc[2]
		t.Run(fmt.Sprintf("%dx%d", rows, keys), func(t *testing.T) {
			pad := -keys & 15
			values := bench.RandF32(tensor.Shape{keys + pad, width}, 17).Storage().F32()
			clear(values[keys*width:])
			cache := latentHalfCache(t, values)
			q := profileBuffer(t, bench.RandF32(tensor.Shape{rows + pad, h * width}, 13).Storage().F32())
			var scores gpudecode.Buffer
			if scoreRows > 0 {
				b, err := (metal.Backend{}).NewDecodeF32Zeros(scoreRows * h * (keys + pad))
				if err != nil {
					t.Fatal(err)
				}
				defer b.Release()
				scores = b
			}
			var want []float32
			for _, extra := range []int{pad, 0} {
				got := make([]float32, (rows+extra)*h*rank+1)
				got[len(got)-1] = -12345
				out := profileBuffer(t, got)
				var trace backend.RecorderProfile
				r, err := (metal.Backend{}).NewDecodeProfilingRecorder(256, &trace)
				if err != nil {
					t.Fatal(err)
				}
				err = r.(selectableLatentAttention).AttendMLALatentsWithOptions(q, cache, out, rows+extra, keys+extra, h, rank, rope, 1.0/24, false, scores)
				if err == nil {
					err = r.Finish()
				}
				r.Free()
				if err != nil {
					t.Fatal(err)
				}
				// The padded medium-context reference can dispatch MPS.
				if (extra == 0 || keys >= 34816) && trace.OmittedMPS != 0 {
					t.Fatalf("expected native products, got %d MPS operations", trace.OmittedMPS)
				}
				if err := out.DownloadF32(got); err != nil {
					t.Fatal(err)
				}
				if got[len(got)-1] != -12345 {
					t.Fatal("overwrote output guard")
				}
				got = got[:rows*h*rank]
				if want == nil {
					want = got
					continue
				}
				for i, v := range got {
					if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || math.Float32bits(v) != math.Float32bits(want[i]) {
						t.Fatalf("row output %d = %g, padded %g", i, v, want[i])
					}
				}
			}
		})
	}
}
