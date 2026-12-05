//go:build goexperiment.simd && (amd64 || arm64) && !(darwin && arm64 && cgo)

package cpu

import (
	"math"
	"runtime"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestShortSIMDF32ProjectionMatchesDense(t *testing.T) {
	if !shortProjectionSIMD() {
		t.Skip("FMA unavailable")
	}
	rows := []int{1, 2}
	if runtime.GOARCH == "arm64" {
		rows = append(rows, 3, 4, 5, 7, 8, 31, 32)
	} else {
		rows = append(rows, 3, 4, 5, 6, 8, 12, 31, 32, 63, 64, 127, 128, 129, 512)
	}
	for _, m := range rows {
		k, n := 68, 144
		if runtime.GOARCH == "amd64" && m == 32 {
			k, n = 512, 576
		}
		if m > 128 {
			k, n = 512, 8192
		}
		checkSIMDF32ProjectionMatchesDense(t, m, k, n)
	}
}

func checkSIMDF32ProjectionMatchesDense(t *testing.T, m, k, n int) {
	t.Helper()
	ctx := backend.NewContext().WithBackend(std)
	x := tensor.Randn(tensor.F32, 19, tensor.Shape{m, k + 5})
	a, err := x.Slice(1, 1, k+1)
	if err != nil {
		t.Fatal(err)
	}
	weights := tensor.Randn(tensor.F32, 29, tensor.Shape{n + 1, k + 3})
	rows, err := weights.Slice(0, 1, n+1)
	if err != nil {
		t.Fatal(err)
	}
	rows, err = rows.Slice(1, 2, k+2)
	if err != nil {
		t.Fatal(err)
	}
	b, err := rows.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	project := matmulRightTransposedSIMDF32
	if m > 2 {
		project = matmulBatchedTransposedSIMDF32
	}
	if !project(a, b, out, m, k, n) {
		t.Fatal("declined a supported finite projection")
	}
	for _, bad := range []bool{false, true} {
		if bad {
			a.SetF64(float64(math.Float32frombits(0xffc00037)), 0, 5)
			b.SetF64(float64(math.Float32frombits(0x7fc00192)), 6, 12)
		}
		want, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{a, b.Contiguous()}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if err := backend.ExecuteInto(ctx, backend.OpMatMul, []*tensor.Tensor{a, b}, []*tensor.Tensor{out}, nil); err != nil {
			t.Fatal(err)
		}
		for i, v := range want[0].Storage().F32() {
			got := out.Storage().F32()[i]
			if math.Float32bits(got) != math.Float32bits(v) {
				t.Fatalf("m=%d, lane %d = %08x, want %08x", m, i, math.Float32bits(got), math.Float32bits(v))
			}
		}
	}
}
