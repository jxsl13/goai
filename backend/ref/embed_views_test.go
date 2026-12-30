package ref_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/tensor"
)

func embeddingView(t testing.TB, dt tensor.Dtype, rows, cols int, layout string) *tensor.Tensor {
	t.Helper()
	shape := tensor.Shape{rows, cols}
	switch layout {
	case "offset":
		shape = tensor.Shape{rows + 1, cols}
	case "padded":
		shape = tensor.Shape{rows, cols + 3}
	case "transposed":
		shape = tensor.Shape{cols, rows}
	}
	base := tensor.New(dt, shape)
	for i := range base.Numel() {
		base.SetF64(float64(i%251-125)/256, i/shape[1], i%shape[1])
	}
	var err error
	switch layout {
	case "offset":
		base, err = base.Slice(0, 1, rows+1)
	case "padded":
		base, err = base.Slice(1, 1, cols+1)
	case "transposed":
		base, err = base.Transpose(0, 1)
	}
	if err != nil {
		t.Fatal(err)
	}
	return base
}

func BenchmarkEmbedViews(b *testing.B) {
	ctx := backend.NewContext().WithBackend(backend.Reference())
	ids := tensor.New(tensor.F32, tensor.Shape{16})
	for i := range 16 {
		ids.SetF64(float64((i%13)*2357), i)
	}
	for _, layout := range []string{"dense", "offset", "padded", "transposed"} {
		b.Run(layout, func(b *testing.B) {
			table := embeddingView(b, tensor.F32, 32768, 512, layout)
			in := []*tensor.Tensor{table, ids}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := backend.Execute(ctx, backend.OpEmbed, in, nil); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestEmbedViews(t *testing.T) {
	ctx := backend.NewContext().WithBackend(backend.Reference())
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, layout := range []string{"dense", "offset", "padded", "transposed"} {
			t.Run(dt.String()+"/"+layout, func(t *testing.T) {
				table := embeddingView(t, dt, 7, 5, layout)
				ids, err := tensor.New(dt, tensor.Shape{6}).Slice(0, 1, 5)
				if err != nil {
					t.Fatal(err)
				}
				for i, r := range []int{6, 0, 3, 6} {
					ids.SetF64(float64(r), i)
				}
				table.SetF64(math.Copysign(0, -1), 6, 1)
				table.SetF64(math.Inf(1), 0, 4)
				got, err := backend.Execute(ctx, backend.OpEmbed, []*tensor.Tensor{table, ids}, nil)
				if err != nil {
					t.Fatal(err)
				}
				for i, r := range []int{6, 0, 3, 6} {
					for j := range 5 {
						if math.Float64bits(got[0].AtF64(i, j)) != math.Float64bits(table.AtF64(r, j)) {
							t.Fatalf("mismatch at %d,%d", i, j)
						}
					}
				}
				got[0].SetF64(777, 0, 0)
				if table.AtF64(6, 0) == 777 || got[0].AtF64(3, 0) == 777 {
					t.Fatal("gathered rows alias source or each other")
				}
				for _, bad := range []int{-1, 7} {
					ids.SetF64(float64(bad), 3)
					if _, err := backend.Execute(ctx, backend.OpEmbed, []*tensor.Tensor{table, ids}, nil); err == nil {
						t.Fatalf("accepted id %d", bad)
					}
				}
			})
		}
	}
}

func TestEmbedTransposedTail(t *testing.T) {
	ctx := backend.NewContext().WithBackend(backend.Reference())
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		table := embeddingView(t, dt, 71, 37, "transposed")
		ids := tensor.New(dt, tensor.Shape{67})
		for i := range 67 {
			ids.SetF64(float64(i*29%71), i)
		}
		out, err := backend.Execute(ctx, backend.OpEmbed, []*tensor.Tensor{table, ids}, nil)
		if err != nil {
			t.Fatal(err)
		}
		for i := range 67 {
			for j := range 37 {
				if out[0].AtF64(i, j) != table.AtF64(i*29%71, j) {
					t.Fatalf("%v at [%d,%d]", dt, i, j)
				}
			}
		}
	}
}
