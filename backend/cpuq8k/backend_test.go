//go:build q8k && cgo && (arm64 || amd64) && (darwin || linux)

package cpuq8k_test

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpuq8k"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func uploader(t *testing.T) backend.ResidentQuantMatMuler {
	t.Helper()
	p, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		t.Skip("requires a supported CPU vector instruction set")
	}
	return p.(backend.ResidentQuantMatMuler)
}

// The input blocks use alternating signed extrema and exact dyadic values.
// Every value is represented exactly by Q8_K, so the scalar oracle can use
// ordinary floating point with the independently decoded weight matrix.
func TestPreparedProducts(t *testing.T) {
	const rows, cols = 68, 768
	for _, qt := range []gguf.QuantType{gguf.Q4_K, gguf.Q6_K} {
		t.Run(fmt.Sprint(qt), func(t *testing.T) {
			matrix := tensor.New(tensor.F32, tensor.Shape{rows, cols})
			for i := range matrix.Storage().F32() {
				matrix.Storage().F32()[i] = float32(math.Sin(float64(i)*.97) * math.Cos(float64(i/23)*.01))
			}
			raw, err := gguf.Quantize(matrix, qt)
			if err != nil {
				t.Fatal(err)
			}
			decoded, err := gguf.Dequantize(raw, qt, rows*cols)
			if err != nil {
				t.Fatal(err)
			}
			w, err := uploader(t).UploadQuant(raw, uint32(qt), rows, cols)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = w.Close() })
			base := tensor.New(tensor.F32, tensor.Shape{cols + 2, 3})
			sub, err := base.Slice(0, 1, cols+1)
			if err != nil {
				t.Fatal(err)
			}
			sub, err = sub.Slice(1, 1, 2)
			if err != nil {
				t.Fatal(err)
			}
			x, err := sub.Transpose(0, 1)
			if err != nil {
				t.Fatal(err)
			}
			for i := range cols {
				v := float64((13*i)%255-127) / 64
				if i/256 == 1 {
					v = 0
				}
				if i/256 == 2 && i%256 == 0 {
					v = 127.0 / 64
				}
				x.SetF64(v, 0, i)
			}
			got, err := w.QMatMul(x)
			if err != nil {
				t.Fatal(err)
			}
			for row := range rows {
				var want float64
				for p, v := range decoded.Storage().F32()[row*cols:][:cols] {
					want += float64(v) * x.AtF64(0, p)
				}
				if v := got.AtF64(0, row); !(math.Abs(v-want) <= 2e-5*(1+math.Abs(want))) {
					t.Fatalf("row %d: got %g, want %g", row, v, want)
				}
			}
			// A second independent prepared handle can be closed while readers
			// use the first. Concurrent calls own their activations and output.
			other, err := uploader(t).UploadQuant(raw, uint32(qt), rows, cols)
			if err != nil {
				t.Fatal(err)
			}
			if err := other.Close(); err != nil {
				t.Fatal(err)
			}
			var wg sync.WaitGroup
			for range 4 {
				wg.Go(func() {
					again, err := w.QMatMul(x)
					if err != nil {
						t.Error(err)
						return
					}
					if !slices.Equal(again.Storage().F32(), got.Storage().F32()) {
						t.Error("concurrent result changed")
					}
				})
			}
			wg.Wait()
		})
	}
}

func TestFallbackAndClose(t *testing.T) {
	const rows, cols = 8, 256
	matrix := tensor.New(tensor.F32, tensor.Shape{rows, cols})
	for i := range matrix.Storage().F32() {
		matrix.Storage().F32()[i] = float32(i%17-8) / 4
	}
	raw, err := gguf.Quantize(matrix, gguf.Q4_K)
	if err != nil {
		t.Fatal(err)
	}
	p := uploader(t)
	w, err := p.UploadQuant(raw, uint32(gguf.Q4_K), rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	// The upload owns a snapshot, including the ordinary batched fallback.
	original := slices.Clone(raw)
	clear(raw)
	raw = original
	for _, tc := range []struct {
		m     int
		dtype tensor.Dtype
		v     float64
	}{{2, tensor.F32, 0.3}, {1, tensor.F64, -0.7}, {1, tensor.F32, math.NaN()}, {1, tensor.F32, math.Inf(1)}, {1, tensor.F32, math.SmallestNonzeroFloat32}, {0, tensor.F32, 0}} {
		x := tensor.New(tc.dtype, tensor.Shape{tc.m, cols})
		if tc.m > 0 {
			x.SetF64(tc.v, 0, 0)
		}
		want, err := gguf.QMatMul(x, raw, gguf.Q4_K, rows, cols)
		if err != nil {
			t.Fatal(err)
		}
		got, err := w.QMatMul(x)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.EqualFunc(want.Storage().F32(), got.Storage().F32(), func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
			t.Fatalf("fallback mismatch for %+v", tc)
		}
	}
	if _, err := w.QMatMul(tensor.New(tensor.F32, tensor.Shape{1, 2})); err == nil {
		t.Fatal("accepted wrong activation dimensions")
	}
	if _, err := p.UploadQuant(raw, uint32(gguf.Q8_0), rows, cols); !errors.Is(err, backend.ErrQuantUnsupported) {
		t.Fatalf("unsupported type returned %v", err)
	}
	if _, err := p.UploadQuant(raw[:len(raw)-1], uint32(gguf.Q4_K), rows, cols); err == nil {
		t.Fatal("accepted truncated weight")
	}
	if _, err := p.UploadQuant(raw, uint32(gguf.Q4_K), rows, cols-1); err == nil {
		t.Fatal("accepted incomplete block")
	}
	for range 2 {
		if err := w.Close(); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := w.QMatMul(tensor.New(tensor.F32, tensor.Shape{1, cols})); err == nil {
		t.Fatal("used a closed weight")
	}
}

func Example() {
	saved := backend.Preference()
	defer backend.SetPreference(saved...)
	if b, ok := backend.Get(backend.CPUQ8K); ok {
		backend.SetPreference(b.Name(), backend.CPU)
	}
	fmt.Println(backend.Default().Device().Kind() == tensor.KindCPU)
	// Output: true
}

func TestPreparedProjectionGroup(t *testing.T) {
	const cols = 512
	p := uploader(t)
	group := p.(backend.ResidentQuantMatMulGrouper)
	input := tensor.New(tensor.F32, tensor.Shape{1, cols})
	for i := range input.Storage().F32() {
		input.Storage().F32()[i] = float32(math.Sin(float64(i) * .17))
	}
	var handles []backend.ResidentWeight
	var want [][]float32
	for i, qt := range []gguf.QuantType{gguf.Q4_K, gguf.Q6_K, gguf.Q4_K} {
		rows := []int{224, 68, 96}[i]
		matrix := tensor.New(tensor.F32, tensor.Shape{rows, cols})
		for j := range matrix.Storage().F32() {
			matrix.Storage().F32()[j] = float32(math.Cos(float64(i+j) * .89))
		}
		raw, err := gguf.Quantize(matrix, qt)
		if err != nil {
			t.Fatal(err)
		}
		w, err := p.UploadQuant(raw, uint32(qt), rows, cols)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := w.Close(); err != nil {
				t.Error(err)
			}
		})
		handles = append(handles, w)
		ordinary, err := w.QMatMul(input)
		if err != nil {
			t.Fatal(err)
		}
		want = append(want, ordinary.Storage().F32())
	}
	for count := 2; count <= len(handles); count++ {
		got, handled, err := group.QMatMulResidentGroup(input, handles[:count])
		if err != nil || !handled {
			t.Fatalf("group of %d handled=%t, err=%v", count, handled, err)
		}
		for i, w := range want[:count] {
			if !slices.EqualFunc(got[i].Storage().F32(), w, func(a, b float32) bool {
				return math.Float32bits(a) == math.Float32bits(b)
			}) {
				t.Fatalf("group of %d changed projection %d", count, i)
			}
		}
	}
	input.Storage().F32()[0] = float32(math.Inf(1))
	if _, handled, err := group.QMatMulResidentGroup(input, handles); handled || err != nil {
		t.Fatalf("nonfinite group handled=%t, err=%v", handled, err)
	}
}
