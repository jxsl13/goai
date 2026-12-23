//go:build cgo && (darwin || linux)

package cpuq8k

import (
	"encoding/binary"
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestQ5ExactProjectionMatchesDecode(t *testing.T) {
	active, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		t.Skip("requires ARM64 CPUQ8K")
	}
	strict := active.(interface {
		QMatMulStrictBatch(*tensor.Tensor, []byte, uint32, int, int) (*tensor.Tensor, error)
	})
	const n, k = 1031, 768
	weights := tensor.New(tensor.F32, tensor.Shape{n, k})
	for i := range weights.Storage().F32() {
		weights.Storage().F32()[i] = float32(math.Sin(float64(i)*.97)) * .125
	}
	packed, err := gguf.Quantize(weights, gguf.Q5_K)
	if err != nil {
		t.Fatal(err)
	}
	const qt = uint32(gguf.Q5_K)
	input := tensor.New(tensor.F32, tensor.Shape{33, k})
	for i := range input.Storage().F32() {
		input.Storage().F32()[i] = float32(math.Cos(float64(i) * .71))
	}
	for _, rows := range []int{1, 2, 5, 32} {
		x, err := input.Slice(0, 1, rows+1)
		if err != nil {
			t.Fatal(err)
		}
		var got *tensor.Tensor
		if rows == 1 {
			got, err = active.(backend.QuantMatMuler).QMatMul(x, packed, qt, n, k)
		} else {
			got, err = strict.QMatMulStrictBatch(x, packed, qt, n, k)
		}
		if err != nil {
			t.Fatal(err)
		}
		for i := range rows {
			row, err := x.Slice(0, i, i+1)
			if err != nil {
				t.Fatal(err)
			}
			want, err := gguf.QMatMul(row, packed, gguf.Q5_K, n, k)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.EqualFunc(got.Storage().F32()[i*n:][:n], want.Storage().F32(),
				func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
				t.Fatalf("batch %d row %d changed the GGUF projection", rows, i)
			}
		}
	}
	x, err := input.Slice(0, 1, 3)
	if err != nil {
		t.Fatal(err)
	}
	input.Storage().F32()[k] = float32(math.Inf(1))
	if _, err := strict.QMatMulStrictBatch(x, packed, qt, n, k); !errors.Is(err, backend.ErrQuantUnsupported) {
		t.Fatalf("strict Q5_K batch accepted nonfinite activation: %v", err)
	}
}

func TestRebasedQ5PreservesProjectionAndWireBytes(t *testing.T) {
	if _, ok := backend.Get(backend.CPUQ8K); !ok {
		t.Skip("requires ARM64 CPUQ8K")
	}
	const n, k = 4097, 2048
	raw := make([]byte, n*(k/256)*q5RawBlockBytes)
	for offset := 0; offset < len(raw); offset += q5RawBlockBytes {
		block := raw[offset:][:q5RawBlockBytes]
		binary.LittleEndian.PutUint16(block, 0x2000)
		binary.LittleEndian.PutUint16(block[2:], 0x1c00)
		for j := 4; j < 16; j++ {
			block[j] = 0x11
		}
		for j := 16; j < len(block); j++ {
			block[j] = byte((offset/176 + j*71) % 256)
		}
	}
	p := provider{pool: &workerPool{limit: 2, groupLimit: 2}}
	upload := func(t *testing.T, raw []byte, layout q5Layout) *exactQ5Weight {
		t.Helper()
		w, err := p.uploadExactQ5(raw, n, k)
		if err != nil {
			t.Fatal(err)
		}
		weight := w.(*exactQ5Weight)
		t.Cleanup(func() { _ = weight.Close() })
		if weight.layout != layout || !slices.Equal(raw, weight.original()) {
			t.Fatalf("layout = %d, want %d with original GGUF bytes", weight.layout, layout)
		}
		return weight
	}
	weight := upload(t, raw, q5Rebased)
	x := tensor.New(tensor.F32, tensor.Shape{17, k})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = float32(math.Sin(float64(i)*0.041)) * 0.125
	}
	for _, rows := range []int{1, 5, 17} {
		in, err := x.Slice(0, 0, rows)
		if err != nil {
			t.Fatal(err)
		}
		var native *tensor.Tensor
		if rows == 1 {
			native, err = weight.QMatMul(in)
		} else {
			native, err = weight.QMatMulStrictBatch(in, nil)
		}
		if err != nil {
			t.Fatal(err)
		}
		for row := range rows {
			one, err := in.Slice(0, row, row+1)
			if err != nil {
				t.Fatal(err)
			}
			want, err := gguf.QMatMul(one, raw, gguf.Q5_K, n, k)
			if err != nil {
				t.Fatal(err)
			}
			for col, value := range want.Storage().F32() {
				got := native.Storage().F32()[row*n+col]
				if math.Float32bits(got) != math.Float32bits(value) {
					t.Fatalf("%d rows, row %d column %d: got %g, want %g", rows, row, col, got, value)
				}
			}
		}
	}

	for _, tc := range []struct {
		name   string
		d, dm  uint16
		layout q5Layout
	}{
		{"rounded bias", 0x3c00, 0x0001, q5Packed},
		{"negative zero", 0xa000, 0x0000, q5Packed},
		{"nonfinite scale", 0x7c00, 0x1c00, q5Raw},
	} {
		t.Run(tc.name, func(t *testing.T) {
			copyRaw := slices.Clone(raw)
			binary.LittleEndian.PutUint16(copyRaw, tc.d)
			binary.LittleEndian.PutUint16(copyRaw[2:], tc.dm)
			upload(t, copyRaw, tc.layout)
		})
	}
}

func TestResidentQ5MatchesExactProjection(t *testing.T) {
	active, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		t.Skip("requires ARM64 CPUQ8K")
	}
	const n, k, qt = 4097, 2048, uint32(gguf.Q5_K)
	raw := make([]byte, n*(k/256)*q5RawBlockBytes)
	for i := range raw {
		raw[i] = byte((i*37 + i/113) % 256)
	}
	for i := 0; i < len(raw); i += q5RawBlockBytes {
		raw[i], raw[i+1], raw[i+2], raw[i+3] = byte(i/q5RawBlockBytes), 0x20, byte(i/143), 0x1c
	}
	// Cover binary16's finite extremes, subnormal scales and both signs
	// of zero, along with the ordinary scales in the rest of the matrix.
	edgeScales := [...]uint16{0, 0x8000, 1, 0x8001, 0x03ff, 0x83ff, 0x7bff, 0xfbff}
	for i, scale := range edgeScales {
		pos := i * q5RawBlockBytes
		binary.LittleEndian.PutUint16(raw[pos:], scale)
		binary.LittleEndian.PutUint16(raw[pos+2:], edgeScales[len(edgeScales)-i-1])
	}
	factory := active.(backend.ResidentQuantMatMuler)
	resident, err := factory.UploadQuant(raw, qt, n, k)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = resident.Close() })
	w := resident.(*exactQ5Weight)
	if !slices.Equal(raw, w.original()) {
		t.Fatal("Q5_K packing did not retain the exact GGUF bytes")
	}

	// Exercise several packed groups and both tail paths.
	x := tensor.New(tensor.F32, tensor.Shape{19, k})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = float32(math.Sin(float64(i)*.041)) * .05
	}
	dst := tensor.New(tensor.F32, tensor.Shape{19, n})
	got, err := w.QMatMulStrictBatch(x, dst)
	if err != nil {
		t.Fatal(err)
	}
	if got != dst {
		t.Fatal("strict Q5_K batch discarded its destination")
	}
	reusable := tensor.New(tensor.F32, tensor.Shape{1, n})
	sameBits := func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }
	for i := range x.Shape()[0] {
		row, err := x.Slice(0, i, i+1)
		if err != nil {
			t.Fatal(err)
		}
		want, err := active.(backend.QuantMatMuler).QMatMul(row, raw, qt, n, k)
		if err != nil {
			t.Fatal(err)
		}
		if err := w.QMatMulInto(row, reusable); err != nil {
			t.Fatal(err)
		}
		if !slices.EqualFunc(want.Storage().F32(), reusable.Storage().F32(), sameBits) ||
			!slices.EqualFunc(want.Storage().F32(), got.Storage().F32()[i*n:][:n], sameBits) {
			t.Fatalf("resident Q5_K changed exact results for row %d", i)
		}
	}

	generic, err := w.QMatMul(x)
	if err != nil {
		t.Fatal(err)
	}
	want, err := gguf.QMatMul(x, raw, gguf.Q5_K, n, k)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.EqualFunc(want.Storage().F32(), generic.Storage().F32(), sameBits) {
		t.Fatal("generic Q5_K prefill changed the GGUF projection")
	}

	// Nonfinite scales use the ordinary Q5_K path, where dequantization
	// keeps its original multiply and subtract.
	row, err := x.Slice(0, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	for _, scale := range []uint16{0x7c00, 0xfc00, 0x7e01} {
		binary.LittleEndian.PutUint16(raw, scale)
		exceptional, err := factory.UploadQuant(raw, qt, n, k)
		if err != nil {
			t.Fatal(err)
		}
		err = exceptional.(*exactQ5Weight).QMatMulInto(row, reusable)
		_ = exceptional.Close()
		if err != nil {
			t.Fatal(err)
		}
		ordinary, err := active.(backend.QuantMatMuler).QMatMul(row, raw, qt, n, k)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.EqualFunc(reusable.Storage().F32(), ordinary.Storage().F32(), sameBits) {
			t.Fatalf("resident Q5_K changed results for nonfinite scale %04x", scale)
		}
	}
}
