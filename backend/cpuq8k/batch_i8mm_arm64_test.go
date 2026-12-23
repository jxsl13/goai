//go:build cgo && (darwin || linux)

package cpuq8k

import (
	"bytes"
	"errors"
	"math"
	"runtime"
	"slices"
	"strconv"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestI8MMBatchMatchesIndividual(t *testing.T) {
	if !i8mmBatchAvailable {
		t.Skip("requires ARM64 I8MM")
	}
	cpu, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		t.Skip("requires the CPUQ8K backend")
	}
	p := cpu.(backend.ResidentQuantMatMuler)
	sizes := []int{17, maxI8MMRows + 1}
	if runtime.GOOS == "darwin" {
		sizes = append(sizes, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 22, 24, 26, 28, 31, 32, 33, 48, 65, 128)
	}
	for _, rows := range sizes {
		t.Run(strconv.Itoa(rows), func(t *testing.T) {
			testI8MMBatchRows(t, p, rows)
		})
	}
}

func testI8MMBatchRows(t *testing.T, p backend.ResidentQuantMatMuler, rows int) {
	t.Helper()
	const n, k = 132, 768
	equal := func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }
	for _, qt := range []gguf.QuantType{gguf.Q4_K, gguf.Q6_K} {
		w := tensor.New(tensor.F32, tensor.Shape{n, k})
		for i := range w.Storage().F32() {
			w.Storage().F32()[i] = float32(math.Sin(float64(i) * .97))
		}
		raw, err := gguf.Quantize(w, qt)
		if err != nil {
			t.Fatal(err)
		}
		resident, err := p.UploadQuant(raw, uint32(qt), n, k)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = resident.Close() })
		x := tensor.New(tensor.F32, tensor.Shape{rows, k})
		data := x.Storage().F32()
		for i := range data {
			data[i] = float32(math.Cos(float64(i) * .71))
		}
		got, err := resident.QMatMul(x)
		if err != nil {
			t.Fatal(err)
		}
		if rows <= shortI8MMPrefillRows {
			dst := tensor.New(tensor.F32, tensor.Shape{rows, n})
			strict, err := resident.(*weight).QMatMulStrictBatch(x, dst)
			if err != nil {
				t.Fatal(err)
			}
			if strict != dst {
				t.Fatal("strict batch discarded its destination")
			}
			if !slices.EqualFunc(strict.Storage().F32(), got.Storage().F32(), equal) {
				t.Fatalf("format %v: strict batch changed the projection", qt)
			}
		}
		for row := range rows {
			view, err := x.Slice(0, row, row+1)
			if err != nil {
				t.Fatal(err)
			}
			want, err := resident.QMatMul(view)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.EqualFunc(got.Storage().F32()[row*n:][:n], want.Storage().F32(), equal) {
				t.Fatalf("format %v row %d: integer batch changed bits", qt, row)
			}
		}

		data[len(data)-1] = math.Float32frombits(0x7fc01234)
		if rows <= shortI8MMPrefillRows {
			if _, err := resident.(*weight).QMatMulStrictBatch(x, got); !errors.Is(err, backend.ErrQuantUnsupported) {
				t.Fatalf("format %v: strict batch accepted nonfinite input: %v", qt, err)
			}
		}
		got, err = resident.QMatMul(x)
		if err != nil {
			t.Fatal(err)
		}
		want, err := gguf.QMatMul(x, raw, qt, n, k)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.EqualFunc(got.Storage().F32(), want.Storage().F32(), equal) {
			t.Fatalf("format %v: nonfinite input changed fallback bits", qt)
		}
	}
}

func TestI8MMShortGroupMatchesIndependent(t *testing.T) {
	active, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		t.Skip("requires the CPUQ8K backend")
	}
	group, ok := active.(*groupedProvider)
	if !ok || !group.SupportsResidentQuantGroupRows(17) {
		t.Skip("requires an Apple I8MM native projection group")
	}
	for _, rows := range []int{2, 3, 4, 5, 6, 8, 12, 17, 32} {
		t.Run(strconv.Itoa(rows), func(t *testing.T) {
			testI8MMShortGroupRows(t, group, rows)
		})
	}
}

func testI8MMShortGroupRows(t *testing.T, group *groupedProvider, rows int) {
	t.Helper()
	const k = 512
	x := tensor.New(tensor.F32, tensor.Shape{rows, k})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = float32(math.Sin(float64(i) * .63))
	}
	var weights []backend.ResidentWeight
	for i, n := range []int{128, 132, 260} {
		qt := gguf.Q4_K
		if i == 1 {
			qt = gguf.Q6_K
		}
		matrix := tensor.New(tensor.F32, tensor.Shape{n, k})
		for j := range matrix.Storage().F32() {
			matrix.Storage().F32()[j] = float32(math.Cos(float64(j+i) * .89))
		}
		raw, err := gguf.Quantize(matrix, qt)
		if err != nil {
			t.Fatal(err)
		}
		weight, err := group.UploadQuant(raw, uint32(qt), n, k)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = weight.Close() })
		weights = append(weights, weight)
	}
	wantGroup := runtime.GOMAXPROCS(0) > 1
	for _, size := range []int{2, 3} {
		got, used, err := group.QMatMulResidentGroup(x, weights[:size])
		if err != nil || used != wantGroup {
			t.Fatalf("group of %d: used %t, want %t, error %v", size, used, wantGroup, err)
		}
		if !used {
			continue
		}
		for i, w := range weights[:size] {
			want, err := w.QMatMul(x)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.EqualFunc(got[i].Storage().F32(), want.Storage().F32(), func(a, b float32) bool {
				return math.Float32bits(a) == math.Float32bits(b)
			}) {
				t.Fatalf("group of %d: projection %d changed bits", size, i)
			}
		}
	}
}

func TestStrictBatchOutputRejectsAliasedOrMismatchedStorage(t *testing.T) {
	x := tensor.New(tensor.F32, tensor.Shape{2, 256})
	larger := tensor.New(tensor.F32, tensor.Shape{3, 256})
	view, err := larger.Slice(0, 1, 3)
	if err != nil {
		t.Fatal(err)
	}
	for _, reuse := range []*tensor.Tensor{x, larger, view, tensor.New(tensor.F64, x.Shape())} {
		out := strictBatchOutput(x, reuse, 256)
		if out.Storage() == reuse.Storage() || out.Dtype() != tensor.F32 || !out.Shape().Equal(x.Shape()) {
			t.Fatalf("unsafe destination for %v %v offset %d", reuse.Dtype(), reuse.Shape(), reuse.Offset())
		}
	}
}

// BenchmarkI8MMProjection includes activation packing and reuses the
// output buffer. Bypass automatic AMX selection to measure I8MM alone.
func BenchmarkI8MMProjection(b *testing.B) {
	cpu, ok := backend.Get(backend.CPUQ8K)
	if !ok || !i8mmBatchAvailable {
		b.Skip("requires ARM64 I8MM")
	}
	const n, k = 2048, 4096
	x := tensor.New(tensor.F32, tensor.Shape{128, k})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = float32(math.Sin(float64(i) * .07))
	}
	for _, tc := range []struct {
		name string
		qt   gguf.QuantType
	}{{"Q4_K", gguf.Q4_K}, {"Q6_K", gguf.Q6_K}} {
		b.Run(tc.name, func(b *testing.B) {
			qt := tc.qt
			row, err := x.Slice(0, 0, 1)
			if err != nil {
				b.Fatal(err)
			}
			raw, err := gguf.Quantize(row, qt)
			if err != nil {
				b.Fatal(err)
			}
			w, err := cpu.(backend.ResidentQuantMatMuler).UploadQuant(bytes.Repeat(raw, n), uint32(qt), n, k)
			if err != nil {
				b.Fatal(err)
			}
			defer w.Close()
			for _, rows := range []int{2, 4, 6, 8, 10, 12, 16, 24, 32, 64, 128} {
				b.Run(strconv.Itoa(rows), func(b *testing.B) {
					input, err := x.Slice(0, 0, rows)
					if err != nil {
						b.Fatal(err)
					}
					dst := make([]float32, rows*n)
					resident := w.(*weight)
					b.ReportAllocs()
					for b.Loop() {
						if !resident.projectI8MM(input, dst) {
							b.Fatal("projection refused")
						}
					}
				})
			}
		})
	}
}
