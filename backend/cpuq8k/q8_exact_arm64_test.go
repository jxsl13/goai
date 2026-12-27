//go:build cgo && (darwin || linux)

package cpuq8k

import (
	"encoding/binary"
	"errors"
	"math"
	"strconv"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestQ8ExactProjection(t *testing.T) {
	if _, ok := backend.Get(backend.CPUQ8K); !ok {
		t.Skip("requires ARM64 CPUQ8K")
	}
	pool := &workerPool{limit: 8, groupLimit: 4}
	pool.acquire()
	defer pool.release()
	p := provider{pool: pool}
	const qt = uint32(gguf.Q8_0)
	for index, shape := range [][2]int{{7, 96}, {131, 256}, {16, 2048}, {32, 4096}, {131, 256}, {1024, 1024}} {
		// Start cold, then exercise the team borrowed from resident weights.
		if index == 2 {
			if pool.team != nil {
				t.Fatal("projection created a native team")
			}
			pool.resize(8)
			if pool.team == nil {
				t.Fatal("missing resident team")
			}
		}
		n, k := shape[0], shape[1]
		input := tensor.New(tensor.F32, tensor.Shape{33, k})
		for i := range input.Storage().F32() {
			input.Storage().F32()[i] = float32(math.Cos(float64(i) * .041))
		}
		raw := make([]byte, n*(k/32)*34)
		scales := [...]uint16{0, 0x8000, 1, 0x8001, 0x3c00, 0xb254, 0x7bff, 0xfbff}
		for i := 0; i < len(raw); i += 34 {
			binary.LittleEndian.PutUint16(raw[i:], scales[i/34%len(scales)])
			for j := range 32 {
				raw[i+2+j] = byte(37*i + 17*j)
			}
		}
		for _, rows := range []int{1, 2, 3, 4, 5, 7, 8, 31, 32} {
			x, err := input.Slice(0, 1, rows+1)
			if err != nil {
				t.Fatal(err)
			}
			var got *tensor.Tensor
			if rows == 1 {
				got, err = p.QMatMul(x, raw, qt, n, k)
			} else {
				got, err = p.QMatMulStrictBatch(x, raw, qt, n, k)
			}
			if n > 128 && rows < 4 {
				if !errors.Is(err, backend.ErrQuantUnsupported) {
					t.Fatalf("wide projection with %d rows: %v", rows, err)
				}
				continue
			}
			if err != nil {
				t.Fatal(err)
			}
			for i := range rows {
				row, err := x.Slice(0, i, i+1)
				if err != nil {
					t.Fatal(err)
				}
				want, err := gguf.QMatMul(row, raw, gguf.Q8_0, n, k)
				if err != nil {
					t.Fatal(err)
				}
				for j := range n {
					a, b := got.Storage().F32()[i*n+j], want.Storage().F32()[j]
					if math.Float32bits(a) != math.Float32bits(b) {
						t.Fatalf("%dx%d batch %d row %d col %d: got %g, want %g", n, k, rows, i, j, a, b)
					}
				}
			}
		}
		x, err := input.Slice(0, 0, 4)
		if err != nil {
			t.Fatal(err)
		}
		if _, err = p.QMatMulStrictBatch(x, raw[:len(raw)-1], qt, n, k); !errors.Is(err, backend.ErrQuantUnsupported) {
			t.Fatalf("truncated weight: %v", err)
		}
		input.Storage().F32()[3*k+1] = float32(math.NaN())
		if _, err = p.QMatMulStrictBatch(x, raw, qt, n, k); !errors.Is(err, backend.ErrQuantUnsupported) {
			t.Fatalf("nonfinite input: %v", err)
		}
		input.Storage().F32()[3*k+1] = 1
		binary.LittleEndian.PutUint16(raw, 0x7c00)
		if _, err = p.QMatMulStrictBatch(x, raw, qt, n, k); !errors.Is(err, backend.ErrQuantUnsupported) {
			t.Fatalf("infinite scale: %v", err)
		}
	}
}

// Compare a gate submission with the former one-token-at-a-time path.
func BenchmarkQ8GateProjection(b *testing.B) {
	benchmarkQ8Projection(b, 32, 4096, []int{1, 4, 32})
}

func BenchmarkQ8WideProjection(b *testing.B) {
	benchmarkQ8Projection(b, 4096, 1024, []int{4, 7, 32})
}

func benchmarkQ8Projection(b *testing.B, n, k int, batches []int) {
	if _, ok := backend.Get(backend.CPUQ8K); !ok {
		b.Skip("requires ARM64 CPUQ8K")
	}
	pool := &workerPool{limit: 8, groupLimit: 4}
	pool.acquire()
	defer pool.release()
	pool.resize(8)
	p := provider{pool: pool}
	weights := tensor.New(tensor.F32, tensor.Shape{n, k})
	for j := range weights.Storage().F32() {
		weights.Storage().F32()[j] = float32(math.Sin(float64(j) * .043))
	}
	raw, err := gguf.Quantize(weights, gguf.Q8_0)
	if err != nil {
		b.Fatal(err)
	}
	for _, rows := range batches {
		b.Run(strconv.Itoa(rows), func(b *testing.B) {
			x := tensor.New(tensor.F32, tensor.Shape{rows, k})
			for j := range x.Storage().F32() {
				x.Storage().F32()[j] = float32(math.Cos(float64(j) * .071))
			}
			b.Run("row", func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					for i := range rows {
						row := x
						if rows > 1 {
							row = tensor.WrapFloat32(tensor.Shape{1, k}, x.Storage().F32()[i*k:][:k])
						}
						if _, err := gguf.QMatMul(row, raw, gguf.Q8_0, n, k); err != nil {
							b.Fatal(err)
						}
					}
				}
			})
			b.Run("team", func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					if _, err := p.q8Project(x, raw, n, k); err != nil {
						b.Fatal(err)
					}
				}
			})
		})
	}
}
