//go:build goexperiment.simd

package cpu

import (
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestResidentBF16GroupMatchesIndependentProducts(t *testing.T) {
	if !bf16CheckpointSupported {
		t.Skip("packed BF16 projection instructions unavailable")
	}
	const k = 132
	input := tensor.New(tensor.F32, tensor.Shape{2, k})
	for i := range input.Numel() {
		input.Storage().F32()[i] = float32(i%29-14) / 17
	}
	view, err := input.Slice(0, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	var handles []backend.ResidentWeight
	for group, n := range []int{2048, 512, 1536} {
		weight := tensor.New(tensor.F32, tensor.Shape{n, k})
		for i := range weight.Numel() {
			weight.Storage().F32()[i] = float32((i+group*7)%23-11) / 13
		}
		raw, err := gguf.Quantize(weight, gguf.BF16)
		if err != nil {
			t.Fatal(err)
		}
		handle, err := std.UploadQuant(raw, uint32(gguf.BF16), n, k)
		if err != nil {
			t.Fatal(err)
		}
		defer handle.Close()
		handles = append(handles, handle)
	}

	for _, group := range [][]backend.ResidentWeight{handles[:2], handles} {
		got, handled, err := std.QMatMulResidentGroup(view, group)
		if err != nil || !handled {
			t.Fatalf("group of %d: handled=%t err=%v", len(group), handled, err)
		}
		for i, handle := range group {
			want, err := handle.QMatMul(view)
			if err != nil {
				t.Fatal(err)
			}
			if !got[i].Shape().Equal(want.Shape()) || !slices.Equal(got[i].Storage().F32(), want.Storage().F32()) {
				t.Fatalf("group of %d, projection %d differs from independent product", len(group), i)
			}
		}
	}
	for _, rows := range []int{16, 24, 32} {
		if !std.SupportsResidentBF16GroupRows(rows) {
			continue
		}
		input := tensor.New(tensor.F32, tensor.Shape{rows, k})
		for i := range input.Numel() {
			input.Storage().F32()[i] = float32(i%29-14) / 17
		}
		got, handled, err := std.QMatMulResidentGroup(input, handles)
		if err != nil || !handled {
			t.Fatalf("rows %d: handled=%t err=%v", rows, handled, err)
		}
		for i, handle := range handles {
			want, err := handle.QMatMul(input)
			if err != nil {
				t.Fatal(err)
			}
			if !got[i].Shape().Equal(want.Shape()) || !slices.Equal(got[i].Storage().F32(), want.Storage().F32()) {
				t.Fatalf("rows %d, projection %d differs from independent product", rows, i)
			}
		}
	}
	for _, unsupported := range [][]backend.ResidentWeight{{handles[0], handles[0]}, {handles[0], nil}} {
		if _, handled, err := std.QMatMulResidentGroup(view, unsupported); handled || err != nil {
			t.Fatalf("unsupported group: handled=%t err=%v", handled, err)
		}
	}
	if err := handles[1].Close(); err != nil {
		t.Fatal(err)
	}
	if _, handled, err := std.QMatMulResidentGroup(view, handles); handled || err != nil {
		t.Fatalf("closed weight: handled=%t err=%v", handled, err)
	}
}
