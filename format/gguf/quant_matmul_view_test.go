package gguf

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func offsetActivationRow(t *testing.T, width int) *tensor.Tensor {
	t.Helper()
	parent := tensor.FromFloat32(tensor.Shape{3, width}, benchF32(3*width))
	row, err := parent.Slice(0, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	return row
}

func TestQMatMulActivationViews(t *testing.T) {
	const k, n = 256, 9
	w := tensor.FromFloat32(tensor.Shape{n, k}, benchF32(n*k))
	for _, qt := range []QuantType{Q4_K, Q6_K, BF16} {
		raw, err := Quantize(w, qt)
		if err != nil {
			t.Fatal(err)
		}
		for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64, tensor.F16, tensor.BF16} {
			for _, m := range []int{1, 2, 16} {
				parent := tensor.Randn(dtype, 47, tensor.Shape{m + 2, k})
				x, err := parent.Slice(0, 1, m+1)
				if err != nil {
					t.Fatal(err)
				}
				for _, product := range []func(*tensor.Tensor, []byte, QuantType, int, int) (*tensor.Tensor, error){QMatMul, QMatMulF32} {
					want, err := product(x.Contiguous(), raw, qt, n, k)
					if err != nil {
						t.Fatal(err)
					}
					got, err := product(x, raw, qt, n, k)
					if err != nil {
						t.Fatal(err)
					}
					if !slices.EqualFunc(got.Storage().F32(), want.Storage().F32(), func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
						t.Fatalf("different product for %v %v with %d rows", qt, dtype, m)
					}
				}
			}
		}
	}
}

func TestQMatMulEmptyOffsetView(t *testing.T) {
	const k = 256
	parent := tensor.New(tensor.F32, tensor.Shape{2, k})
	x, err := parent.Slice(0, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	out, err := QMatMul(x, make([]byte, q4kBlockSize), Q4_K, 1, k)
	if err != nil {
		t.Fatal(err)
	}
	if !out.Shape().Equal(tensor.Shape{0, 1}) {
		t.Fatalf("unexpected empty product shape %v", out.Shape())
	}
	emptyCols, err := x.Slice(1, k, k)
	if err != nil {
		t.Fatal(err)
	}
	out, err = QMatMul(emptyCols, nil, Q4_K, 1, 0)
	if err != nil || !out.Shape().Equal(tensor.Shape{0, 1}) {
		t.Fatalf("empty offset past storage: got %v, error %v", out, err)
	}
	single, err := parent.Slice(0, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	emptyCols, err = single.Slice(1, k, k)
	if err != nil {
		t.Fatal(err)
	}
	out, err = QMatMul(emptyCols, nil, Q4_K, 3, 0)
	if err != nil || !out.Shape().Equal(tensor.Shape{1, 3}) {
		t.Fatalf("empty contraction: got %v, error %v", out, err)
	}
	for _, v := range out.Storage().F32() {
		if v != 0 {
			t.Fatal("empty contraction has a nonzero output")
		}
	}
	for _, qt := range []QuantType{F16, F32} {
		out, err := QMatMul(emptyCols, nil, qt, 3, 0)
		if err != nil || !out.Shape().Equal(tensor.Shape{1, 3}) {
			t.Fatalf("format %d empty contraction: got %v, error %v", qt, out, err)
		}
	}
	if _, err := QMatMul(emptyCols, nil, QuantType(24), 3, 0); err == nil {
		t.Fatal("empty contraction accepted an unsupported weight type")
	}
}

func TestQMatMulStridedActivation(t *testing.T) {
	const k = 256
	matrix := tensor.Randn(tensor.F32, 9, tensor.Shape{k, 2})
	column, err := matrix.Slice(1, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	x, err := column.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	w, err := Quantize(tensor.Randn(tensor.F32, 7, tensor.Shape{1, k}), Q4_K)
	if err != nil {
		t.Fatal(err)
	}
	want, err := QMatMul(x.Contiguous(), w, Q4_K, 1, k)
	if err != nil {
		t.Fatal(err)
	}
	got, err := QMatMul(x, w, Q4_K, 1, k)
	if err != nil || got.AtF64(0, 0) != want.AtF64(0, 0) {
		t.Fatalf("strided product: got %v, error %v, want %v", got, err, want)
	}
	if _, _, err := QMatMulPair(x, w, w, Q4_K, 1, k); err == nil {
		t.Fatal("paired projection accepted a strided row")
	}
	if _, err := QMatMulTriple(x, [3][]byte{w, w, w}, [3]QuantType{Q4_K, Q4_K, Q4_K}, [3]int{1, 1, 1}, k); err == nil {
		t.Fatal("triple projection accepted a strided row")
	}
}
