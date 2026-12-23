//go:build darwin && cgo

package metal_test

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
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
			shapes = append(shapes, [3]int{129, 512, 512}, [3]int{130, 1024, 260})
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

func TestMappedEagerBF16Projection(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	const width = 512
	weight := tensor.New(tensor.F32, tensor.Shape{width, width})
	for i := range width {
		weight.Storage().F32()[i*width+i] = 0x1p22
	}
	bytes, err := gguf.Quantize(weight, gguf.BF16)
	if err != nil {
		t.Fatal(err)
	}
	const name = "output.weight"
	model := mappedProjectionFixture(t, name, bytes, gguf.BF16, width, width)
	defer model.Close()
	pages, offset, ok := model.MappedTensorPages(name)
	if !ok {
		t.Fatal("could not map BF16 weight pages")
	}
	dev := metal.Backend{}
	resident, err := dev.MapQuant(pages, offset, uint32(gguf.BF16), width, width)
	if err != nil {
		t.Fatal(err)
	}
	defer resident.Close()
	const rows = 129
	x := tensor.New(tensor.F32, tensor.Shape{rows, width})
	for i := range x.Numel() {
		x.Storage().F32()[i] = float32(i%17) * 0x1p-22
	}
	check := func(y *tensor.Tensor, err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range y.Storage().F32() {
			if want := float32(i % 17); v != want {
				t.Fatalf("output %d = %g, want %g", i, v, want)
			}
		}
	}
	check(resident.QMatMul(x))
	narrow, err := x.Slice(0, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := resident.QMatMul(narrow); !errors.Is(err, backend.ErrQuantUnsupported) {
		t.Fatalf("small eager BF16 projection returned %v", err)
	}
	linear, err := nn.NewMappedQuantLinear(model.Tensors[name], pages, offset)
	if err != nil {
		t.Fatal(err)
	}
	defer linear.Close()
	check(linear.Forward(backend.NewContext().WithBackend(dev), narrow))
}

func TestMappedEagerF16Projection(t *testing.T) {
	if runtime.GOARCH != "arm64" || !metal.Available() {
		t.Skip("requires Metal")
	}
	const rows, k, n = 196, 1024, 512
	const name = "v.blk.0.attn_out.weight"
	weights := tensor.FromFloat64(tensor.Shape{n, k}, qmRand(n*k, 29))
	data, err := gguf.Quantize(weights, gguf.F16)
	if err != nil {
		t.Fatal(err)
	}
	model := mappedProjectionFixture(t, name, data, gguf.F16, n, k)
	defer model.Close()
	pages, offset, ok := model.MappedTensorPages(name)
	if !ok {
		t.Fatal("could not map F16 weight pages")
	}
	dev := metal.Backend{}
	resident, err := dev.MapQuant(pages, offset, uint32(gguf.F16), n, k)
	if err != nil {
		t.Fatal(err)
	}
	defer resident.Close()
	x := tensor.FromFloat64(tensor.Shape{rows, k}, qmRand(rows*k, 17)).Cast(tensor.F32)
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] /= 16
	}
	want, err := gguf.QMatMul(x, data, gguf.F16, n, k)
	if err != nil {
		t.Fatal(err)
	}
	check := func(y *tensor.Tensor, err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range y.Storage().F32() {
			ref := float64(want.Storage().F32()[i])
			if !(math.Abs(float64(v)-ref) <= 2e-5*math.Max(1, math.Abs(ref))) {
				t.Fatalf("output %d: Metal=%g CPU=%g", i, v, ref)
			}
		}
	}
	// Both row counts meet the F16 kernel's geometry requirements. For
	// this mapped weight the reported capability depends on Apple family 7,
	// which some virtual Metal devices do not expose.
	route, ok := resident.(interface{ CanReducePrefillRows(int, int) bool })
	if !ok {
		t.Fatal("mapped F16 weight did not report its prefill capability")
	}
	native := route.CanReducePrefillRows(rows, 128)
	if metal.DeviceName() == "Apple M2 Pro" && !native {
		t.Fatal("M2 Pro must retain its native mapped F16 projection")
	}
	got, err := resident.QMatMul(x)
	if native {
		check(got, err)
	} else if !errors.Is(err, backend.ErrQuantUnsupported) {
		t.Fatalf("unsupported native F16 projection returned %v", err)
	}
	narrow, err := x.Slice(0, 0, 31)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := resident.QMatMul(narrow); !errors.Is(err, backend.ErrQuantUnsupported) {
		t.Fatalf("small eager F16 projection returned %v", err)
	}
	linear, err := nn.NewMappedQuantLinear(model.Tensors[name], pages, offset)
	if err != nil {
		t.Fatal(err)
	}
	defer linear.Close()
	ctx := backend.NewContext().WithBackend(dev)
	check(linear.Forward(ctx, x))
	check(linear.Forward(ctx, narrow))
}

// The kernel pads batches that end in a partial 64-row tile.
func TestMappedF16ProjectionPartialTiles(t *testing.T) {
	if runtime.GOARCH != "arm64" || !metal.Available() {
		t.Skip("requires Metal")
	}
	const k, n = 512, 256
	const name = "mm.0.weight"
	data, err := gguf.Quantize(tensor.FromFloat64(tensor.Shape{n, k}, qmRand(n*k, 29)), gguf.F16)
	if err != nil {
		t.Fatal(err)
	}
	model := mappedProjectionFixture(t, name, data, gguf.F16, n, k)
	defer model.Close()
	pages, offset, ok := model.MappedTensorPages(name)
	if !ok {
		t.Fatal("could not map F16 weight pages")
	}
	resident, err := metal.Backend{}.MapQuant(pages, offset, uint32(gguf.F16), n, k)
	if err != nil {
		t.Fatal(err)
	}
	defer resident.Close()
	// The larger batch leaves other values in the reused scratch.
	for _, rows := range []int{260, 33, 63, 64, 65, 100, 129} {
		x := tensor.FromFloat64(tensor.Shape{rows, k}, qmRand(rows*k, rows)).Cast(tensor.F32)
		for i := range x.Storage().F32() {
			x.Storage().F32()[i] /= 16
		}
		want, err := gguf.QMatMul(x, data, gguf.F16, n, k)
		if err != nil {
			t.Fatal(err)
		}
		got, err := resident.QMatMul(x)
		if errors.Is(err, backend.ErrQuantUnsupported) {
			t.Skip("this GPU has no matrix products with F16 weights")
		}
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range got.Storage().F32() {
			ref := float64(want.Storage().F32()[i])
			if !(math.Abs(float64(v)-ref) <= 2e-5*math.Max(1, math.Abs(ref))) {
				t.Fatalf("%d rows: output %d = %g, CPU = %g", rows, i, v, ref)
			}
		}
	}
}
