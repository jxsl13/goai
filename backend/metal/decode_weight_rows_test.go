//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// A row view of a packed [gate|up] weight must project exactly like a
// separate upload of the same rows, and closing it must leave the packed
// weight usable.
func TestDecodeWeightRowsMatchesSeparateUpload(t *testing.T) {
	requireMetalProfile(t)
	const k, half = 256, 512
	for _, qt := range []gguf.QuantType{gguf.Q8_0, gguf.Q4_K, gguf.Q6_K} {
		t.Run(fmt.Sprint(qt), func(t *testing.T) {
			values := tensor.New(tensor.F32, tensor.Shape{2 * half, k})
			for i := range 2 * half * k {
				values.Storage().F32()[i] = float32((i*97)%201-100) / 200
			}
			raw, err := gguf.Quantize(values, qt)
			if err != nil {
				t.Fatal(err)
			}
			dev := metal.Backend{}
			packed, err := dev.UploadDecodeWeight(raw, uint32(qt), 2*half, k)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = packed.Close() })
			separate, err := dev.UploadDecodeWeight(raw[len(raw)/2:], uint32(qt), half, k)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = separate.Close() })
			view, err := dev.DecodeWeightRows(packed, half, half)
			if err != nil {
				t.Fatal(err)
			}
			project := func(w gpudecode.Weight, rows, n int) []float32 {
				t.Helper()
				input := make([]float32, rows*k)
				for i := range input {
					input[i] = float32((i*31)%89-44) / 80
				}
				out := profileBuffer(t, make([]float32, rows*n))
				r, err := dev.NewDecodeRecorder()
				if err != nil {
					t.Fatal(err)
				}
				defer r.Free()
				if err := r.QMatMulResident(profileBuffer(t, input), w, out, rows); err != nil {
					t.Fatal(err)
				}
				if err := r.Finish(); err != nil {
					t.Fatal(err)
				}
				got := make([]float32, rows*n)
				if err := out.DownloadF32(got); err != nil {
					t.Fatal(err)
				}
				return got
			}
			for _, rows := range []int{1, 4, 64} {
				if got, want := project(view, rows, half), project(separate, rows, half); !slices.Equal(got, want) {
					t.Fatalf("%d rows: the view projects differently from a separate upload", rows)
				}
			}
			whole := project(packed, 1, 2*half)
			if err := view.Close(); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(project(packed, 1, 2*half), whole) {
				t.Fatal("closing the view changed the packed weight")
			}
		})
	}
}

func TestDecodeWeightRowsRejectsInvalidRanges(t *testing.T) {
	requireMetalProfile(t)
	const k, n = 256, 64
	values := tensor.New(tensor.F32, tensor.Shape{n, k})
	raw, err := gguf.Quantize(values, gguf.Q6_K)
	if err != nil {
		t.Fatal(err)
	}
	dev := metal.Backend{}
	w, err := dev.UploadDecodeWeight(raw, uint32(gguf.Q6_K), n, k)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = w.Close() })
	// A Q6_K row of 256 columns is 210 bytes, so row 1 starts unaligned.
	for _, r := range [][2]int{{-1, 8}, {0, 0}, {60, 8}, {1, 8}} {
		if _, err := dev.DecodeWeightRows(w, r[0], r[1]); err == nil {
			t.Fatalf("rows %d..%d: expected an error", r[0], r[0]+r[1])
		}
	}
	if _, err := dev.DecodeWeightRows(nil, 0, 1); err == nil {
		t.Fatal("expected an error for a nil weight")
	}
}
