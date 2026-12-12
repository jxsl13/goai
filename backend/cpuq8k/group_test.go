//go:build cgo && (arm64 || amd64) && (darwin || linux)

package cpuq8k

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestPreparedProjectionGroup(t *testing.T) {
	const cols = 512
	active, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		t.Skip("requires a supported CPU vector instruction set")
	}
	var group groupedProvider
	switch p := active.(type) {
	case *provider:
		group = groupedProvider{p}
	case *groupedProvider:
		group = *p
	default:
		t.Fatalf("unexpected CPUQ8K backend %T", p)
	}
	input := tensor.New(tensor.F32, tensor.Shape{1, cols})
	for i := range input.Storage().F32() {
		input.Storage().F32()[i] = float32(math.Sin(float64(i) * .17))
	}
	var handles []backend.ResidentWeight
	var want [][]float32
	var destinations [3]*tensor.Tensor
	for i, qt := range []gguf.QuantType{gguf.Q4_K, gguf.Q6_K, gguf.Q4_K} {
		rows := []int{cols, 68, 96}[i]
		matrix := tensor.New(tensor.F32, tensor.Shape{rows, cols})
		for j := range matrix.Storage().F32() {
			matrix.Storage().F32()[j] = float32(math.Cos(float64(i+j) * .89))
		}
		raw, err := gguf.Quantize(matrix, qt)
		if err != nil {
			t.Fatal(err)
		}
		w, err := group.UploadQuant(raw, uint32(qt), rows, cols)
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
		destinations[i] = tensor.New(tensor.F32, tensor.Shape{1, rows})
	}
	equalBits := func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }
	for count := 2; count <= len(handles); count++ {
		got, handled, err := group.QMatMulResidentGroup(input, handles[:count])
		if err != nil || !handled {
			t.Fatalf("group of %d handled=%t, err=%v", count, handled, err)
		}
		for i, w := range want[:count] {
			if !slices.EqualFunc(got[i].Storage().F32(), w, equalBits) {
				t.Fatalf("group of %d changed projection %d", count, i)
			}
		}
		for _, out := range destinations[:count] {
			for i := range out.Storage().F32() {
				out.Storage().F32()[i] = float32(math.NaN())
			}
		}
		if handled, err := group.QMatMulResidentGroupInto(input, handles[:count], destinations); err != nil || !handled {
			t.Fatalf("group into of %d handled=%t, err=%v", count, handled, err)
		}
		for i, w := range want[:count] {
			if !slices.EqualFunc(destinations[i].Storage().F32(), w, equalBits) {
				t.Fatalf("group into of %d changed projection %d", count, i)
			}
		}
	}
	for i, handle := range handles {
		out := destinations[i]
		out.Storage().F32()[0] = float32(math.NaN())
		if err := handle.(*weight).QMatMulInto(input, out); err != nil ||
			!slices.EqualFunc(out.Storage().F32(), want[i], equalBits) {
			t.Fatalf("single destination %d changed the projection: %v", i, err)
		}
	}
	invalid := destinations
	invalid[1] = nil
	if handled, err := group.QMatMulResidentGroupInto(input, handles, invalid); handled || err != nil {
		t.Fatalf("group accepted a missing destination: handled=%t, err=%v", handled, err)
	}
	invalid = destinations
	invalid[0] = input
	if handled, err := group.QMatMulResidentGroupInto(input, handles, invalid); handled || err != nil {
		t.Fatalf("group accepted an aliased input: handled=%t, err=%v", handled, err)
	}
	if err := handles[0].(*weight).QMatMulInto(input, input); err != backend.ErrQuantUnsupported {
		t.Fatalf("single projection accepted an aliased input: %v", err)
	}
	input.Storage().F32()[0] = float32(math.Inf(1))
	if _, handled, err := group.QMatMulResidentGroup(input, handles); handled || err != nil {
		t.Fatalf("nonfinite group handled=%t, err=%v", handled, err)
	}
	if handled, err := group.QMatMulResidentGroupInto(input, handles, destinations); handled || err != nil {
		t.Fatalf("nonfinite group into handled=%t, err=%v", handled, err)
	}
	for i, out := range destinations {
		if !slices.EqualFunc(out.Storage().F32(), want[i], equalBits) {
			t.Fatalf("declined group changed destination %d", i)
		}
	}
}
