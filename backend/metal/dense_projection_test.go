//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestResidentDenseProjection(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	for _, format := range []struct {
		name string
		typ  gguf.QuantType
	}{{"F16", gguf.F16}, {"F32", gguf.F32}, {"BF16", gguf.BF16}} {
		shapes := [][3]int{{1, 1031, 15}, {3, 137, 65}, {32, 256, 72}}
		if format.typ == gguf.BF16 {
			shapes = append(shapes, [3]int{129, 512, 512})
		}
		for _, shape := range shapes {
			rows, k, n := shape[0], shape[1], shape[2]
			t.Run(fmt.Sprintf("%s/%dx%dx%d", format.name, rows, k, n), func(t *testing.T) {
				input := tensor.FromFloat64(tensor.Shape{rows, k}, qmRand(rows*k, 17)).Cast(tensor.F32)
				weights := tensor.FromFloat64(tensor.Shape{n, k}, qmRand(n*k, 29))
				data, err := gguf.Quantize(weights, format.typ)
				if err != nil {
					t.Fatal(err)
				}
				want, err := gguf.QMatMul(input, data, format.typ, n, k)
				if err != nil {
					t.Fatal(err)
				}
				w, err := (metal.Backend{}).UploadDecodeWeight(data, uint32(format.typ), n, k)
				if err != nil {
					t.Fatal(err)
				}
				defer w.Close()
				x := profileBuffer(t, input.Storage().F32())
				got := make([]float32, rows*n)
				out := profileBuffer(t, got)
				r, err := metal.NewRecorder()
				if err != nil {
					t.Fatal(err)
				}
				defer r.Free()
				if err := r.QMatMulResident(x, w, out, rows); err != nil {
					t.Fatal(err)
				}
				if err := r.Finish(); err != nil {
					t.Fatal(err)
				}
				if err := out.DownloadF32(got); err != nil {
					t.Fatal(err)
				}
				for i, ref := range want.Storage().F32() {
					if !(math.Abs(float64(got[i])-float64(ref)) <= 2e-5*math.Max(1, math.Abs(float64(ref)))) {
						t.Fatalf("output %d: Metal=%g CPU=%g", i, got[i], ref)
					}
				}
			})
		}
	}
}

func TestResidentF16ProjectionPreservesF32Range(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	const rows, width = 32, 8
	scale := tensor.New(tensor.F32, tensor.Shape{width, width})
	for i := range width {
		scale.Storage().F32()[i*width+i] = 2
	}
	data, err := gguf.Quantize(scale, gguf.F16)
	if err != nil {
		t.Fatal(err)
	}
	weight, err := (metal.Backend{}).UploadDecodeWeight(data, uint32(gguf.F16), width, width)
	if err != nil {
		t.Fatal(err)
	}
	defer weight.Close()
	input := make([]float32, rows*width)
	for i := range input {
		input[i] = 80000 + float32(i)/16
	}
	x := profileBuffer(t, input)
	got := make([]float32, len(input))
	out := profileBuffer(t, got)
	r, err := metal.NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	if err := r.QMatMulResident(x, weight, out, rows); err != nil {
		t.Fatal(err)
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}
	if err := out.DownloadF32(got); err != nil {
		t.Fatal(err)
	}
	for i, value := range input {
		if got[i] != 2*value {
			t.Fatalf("output %d: Metal=%g want=%g", i, got[i], 2*value)
		}
	}
}

func TestMappedBF16PrefillPreservesExponentRange(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	const rows, width = 129, 512
	input := make([]float32, rows*width)
	for i := range input {
		if i%2 == 0 {
			input[i] = 0x1p-22
		} else {
			input[i] = 0x1p30
		}
	}
	x := profileBuffer(t, input)
	r, err := metal.NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	var results [2]*metal.DeviceBuffer
	for product := range results {
		weights := tensor.New(tensor.F32, tensor.Shape{width, width})
		scale := float32(1 + product)
		for i := range width {
			if i%2 == 0 {
				weights.Storage().F32()[i*width+i] = scale * 0x1p22
			} else {
				weights.Storage().F32()[i*width+i] = scale * 0x1p-30
			}
		}
		data, err := gguf.Quantize(weights, gguf.BF16)
		if err != nil {
			t.Fatal(err)
		}
		const name = "output.weight"
		model := mappedProjectionFixture(t, name, data, gguf.BF16, width, width)
		t.Cleanup(func() { _ = model.Close() })
		w, err := (metal.Backend{}).MapDecodeWeight(model, name)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = w.Close() })
		results[product] = profileBuffer(t, make([]float32, rows*width))
		if err := r.QMatMulResident(x, w, results[product], rows); err != nil {
			t.Fatal(err)
		}
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}
	for product, buffer := range results {
		got := make([]float32, rows*width)
		if err := buffer.DownloadF32(got); err != nil {
			t.Fatal(err)
		}
		for i, v := range got {
			if want := float32(1 + product); v != want {
				t.Fatalf("projection %d output %d = %g, want %g", product, i, v, want)
			}
		}
	}
}
