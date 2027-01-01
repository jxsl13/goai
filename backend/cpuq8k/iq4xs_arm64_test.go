//go:build cgo && (darwin || linux)

package cpuq8k

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"runtime"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func iqWeights(n, k, seed int) []byte {
	raw := make([]byte, n*(k/256)*136)
	for i := range raw {
		raw[i] = byte(i*37 + i/11 + seed)
	}
	for i := 0; i < len(raw); i += 136 {
		binary.LittleEndian.PutUint16(raw[i:], uint16(0x0400+(i+seed)%2000))
	}
	return raw
}

func TestIQ4XSStrictBatch(t *testing.T) {
	if _, ok := backend.Get(backend.CPUQ8K); !ok {
		t.Skip("requires CPUQ8K")
	}
	const n, k, qt = 17, 768, uint32(gguf.IQ4_XS)
	p := provider{}
	raw := iqWeights(n, k, 5)
	scales := [...]uint16{0, 0x8000, 1, 0x8001, 0x7bff, 0xfbff, 0x3013}
	for i, s := range scales {
		binary.LittleEndian.PutUint16(raw[i*136:], s)
	}
	input := tensor.New(tensor.F32, tensor.Shape{34, k})
	for i := range input.Storage().F32() {
		input.Storage().F32()[i] = float32(math.Cos(.011 * float64(i)))
	}
	for _, rows := range []int{1, 2, 3, 4, 5, 6, 7, 8, 15, 31, 32, 33} {
		x, err := input.Slice(0, 1, 1+rows)
		if err != nil {
			t.Fatal(err)
		}
		got, err := p.QMatMulStrictBatch(x, raw, qt, n, k)
		if rows < iqMinRows || rows > 32 {
			if !errors.Is(err, backend.ErrQuantUnsupported) {
				t.Fatalf("rows %d: %v", rows, err)
			}
			continue
		}
		if err != nil {
			t.Fatal(err)
		}
		for i := range rows {
			row, err := input.Slice(0, i+1, i+2)
			if err != nil {
				t.Fatal(err)
			}
			ref, err := iqReference(row, raw, n, k)
			if err != nil {
				t.Fatal(err)
			}
			for j, v := range ref.Storage().F32() {
				if math.Float32bits(v) != math.Float32bits(got.Storage().F32()[i*n+j]) {
					t.Fatalf("batch %d row %d column %d mismatch", rows, i, j)
				}
			}
		}
	}
	x := tensor.New(tensor.F32, tensor.Shape{4, k})
	if _, err := p.QMatMulStrictBatch(x, raw[1:], qt, n, k); !errors.Is(err, backend.ErrQuantUnsupported) {
		t.Fatal("accepted truncated weight")
	}
	x.Storage().F32()[k] = float32(math.NaN())
	if _, err := p.QMatMulStrictBatch(x, raw, qt, n, k); !errors.Is(err, backend.ErrQuantUnsupported) {
		t.Fatal("accepted nonfinite output")
	}
}

func TestIQ4XSStrictFFN(t *testing.T) {
	b, ok := backend.Get(backend.CPUQ8K)
	if !ok || !i8mmBatchAvailable {
		t.Skip("requires CPUQ8K with I8MM")
	}
	if _, ok := b.(interface {
		FuseSwiGLUStrictBatch(*tensor.Tensor, *tensor.Tensor) bool
	}); !ok {
		t.Skip("requires strict activation")
	}
	ctx := backend.NewContext().WithBackend(b)
	const k = 256
	makeLayer := func(seed int) *nn.QuantLinear {
		w := &nn.QuantLinear{In: k, Out: k, QT: gguf.IQ4_XS, Weight: iqWeights(k, k, seed)}
		t.Cleanup(func() {
			if err := w.Close(); err != nil {
				t.Error(err)
			}
		})
		return w
	}
	ffn := nn.QuantSwiGLU{Gate: makeLayer(1), Up: makeLayer(73), Down: makeLayer(51)}
	x := tensor.New(tensor.F32, tensor.Shape{7, k})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = float32(math.Sin(.12 * float64(i)))
	}
	got, err := ffn.ForwardWithWorkspace(ctx, x, nn.NewStrictBatchProjectionWorkspace())
	if err != nil {
		t.Fatal(err)
	}
	for i := range x.Shape()[0] {
		row, err := x.Slice(0, i, i+1)
		if err != nil {
			t.Fatal(err)
		}
		ref, err := ffn.Forward(ctx, row)
		if err != nil {
			t.Fatal(err)
		}
		for j, v := range ref.Storage().F32()[:k] {
			if math.Float32bits(v) != math.Float32bits(got.Storage().F32()[i*k+j]) {
				t.Fatalf("row %d column %d mismatch", i, j)
			}
		}
	}
}

// Exercise partial row and channel tiles at several worker limits.
func TestIQ4XSChannelTiles(t *testing.T) {
	if _, ok := backend.Get(backend.CPUQ8K); !ok {
		t.Skip("requires CPUQ8K")
	}
	const rows, n, k = 7, 1027, 1024
	raw := iqWeights(n, k, 41)
	x := tensor.New(tensor.F32, tensor.Shape{rows, k})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = float32(math.Sin(.017 * float64(i)))
	}
	want := make([]float32, 0, rows*n)
	for i := range rows {
		row, err := x.Slice(0, i, i+1)
		if err != nil {
			t.Fatal(err)
		}
		y, err := iqReference(row, raw, n, k)
		if err != nil {
			t.Fatal(err)
		}
		want = append(want, y.Storage().F32()[:n]...)
	}
	previous := runtime.GOMAXPROCS(0)
	defer runtime.GOMAXPROCS(previous)
	for _, limit := range []int{1, 2, 3, previous} {
		runtime.GOMAXPROCS(limit)
		got, err := iqBatch(x, raw, n, k)
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range want {
			if math.Float32bits(got.Storage().F32()[i]) != math.Float32bits(v) {
				t.Fatalf("limit %d, row %d, channel %d differs", limit, i/n, i%n)
			}
		}
	}
}

func BenchmarkIQ4XSChannelTiles(b *testing.B) {
	for _, shape := range [][2]int{{12288, 4096}, {4096, 12288}} {
		n, k := shape[0], shape[1]
		b.Run(fmt.Sprintf("n%d-k%d", n, k), func(b *testing.B) {
			raw := iqWeights(n, k, 41)
			x := tensor.New(tensor.F32, tensor.Shape{32, k})
			for i := range x.Storage().F32() {
				x.Storage().F32()[i] = float32(math.Sin(.017 * float64(i)))
			}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := iqBatch(x, raw, n, k); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
