//go:build blas && cgo && (darwin || linux)

package blas

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"runtime"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestDecodeAttention(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	native, _ := backend.Get(backend.BLAS)
	ctx := backend.NewContext().WithBackend(cpu)
	if policy := os.Getenv("GOAI_TEST_BLAS_ATTENTION_THREADS"); policy != "" && runtime.GOMAXPROCS(0) > 1 {
		workers := nativeAttentionWorkers(runtime.GOMAXPROCS(0))
		switch policy {
		case "heads":
			if workers < 2 {
				t.Fatal("expected independent native head workers")
			}
		case "ordinary":
			if workers != 0 {
				t.Fatal("expected ordinary parallel attention")
			}
		default:
			t.Fatalf("unknown attention threading policy %q", policy)
		}
	}
	rng := rand.New(rand.NewPCG(77537, 821))
	for _, tc := range []struct {
		heads, kv, dim, keys, window int
		scale                        float64
		slopes                       bool
	}{
		{32, 4, 64, 257, 0, 1, false}, {16, 4, 96, 701, 431, .75, true},
		{40, 2, 32, 677, 433, -.75, true}, {24, 4, 80, 383, 300, 1, false}, {16, 4, 67, 541, 0, .75, false},
		{8, 1, 128, 2048, 0, 2, true}, {32, 4, 64, 2067, 0, .125, false},
	} {
		t.Run(fmt.Sprint(tc), func(t *testing.T) {
			matrix := func(rows, cols int, pad int) *tensor.Tensor {
				base := tensor.New(tensor.F32, tensor.Shape{rows + 2, cols + pad + 2})
				for i := range base.Storage().F32() {
					base.Storage().F32()[i] = float32(math.NaN())
				}
				x, err := base.Slice(0, 1, 1+rows)
				if err != nil {
					t.Fatal(err)
				}
				x, err = x.Slice(1, 1, cols+1)
				if err != nil {
					t.Fatal(err)
				}
				for i := range rows {
					if tc.window > 0 && rows == tc.keys && i < rows-tc.window {
						continue
					}
					for j := range cols {
						x.SetF64(2*rng.Float64()-1, i, j)
					}
				}
				return x
			}
			ins := []*tensor.Tensor{matrix(1, tc.heads*tc.dim, 3), matrix(tc.keys, tc.kv*tc.dim, 7), matrix(tc.keys, tc.kv*tc.dim, 5)}
			attrs := backend.AttnAttrs{Heads: tc.heads, KVHeads: tc.kv, Causal: true, Window: tc.window, Scale: tc.scale, ALiBi: tc.slopes}
			if used := decodeAttention(ctx.WithBackend(native), ins, attrs) != nil; used != (nativeAttentionWorkers(runtime.GOMAXPROCS(0)) > 0) {
				t.Fatal("unexpected dispatch for valid row-major views")
			}
			want, err := backend.Execute(ctx, backend.OpMHA, ins, attrs)
			if err != nil {
				t.Fatal(err)
			}
			got, err := backend.Execute(ctx.WithOpBackend(backend.OpMHA, backend.BLAS), backend.OpMHA, ins, attrs)
			if err != nil {
				t.Fatal(err)
			}
			for i, x := range want[0].Storage().F32() {
				y := got[0].Storage().F32()[i]
				if !(math.Abs(float64(x-y)) <= 2e-5) {
					t.Fatalf("output %d = %g, CPU %g", i, y, x)
				}
			}
		})
	}
}

func TestDecodeAttentionFallback(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	native, _ := backend.Get(backend.BLAS)
	ctx := backend.NewContext().WithBackend(cpu)
	const keys = 257
	attrs := backend.AttnAttrs{Heads: 32, KVHeads: 4}
	makeInputs := func(rows, keys int) []*tensor.Tensor {
		ins := []*tensor.Tensor{tensor.New(tensor.F32, tensor.Shape{rows, 2048}), tensor.New(tensor.F32, tensor.Shape{keys, 256}), tensor.New(tensor.F32, tensor.Shape{keys, 256})}
		for _, x := range ins {
			for i := range x.Storage().F32() {
				x.Storage().F32()[i] = float32((13*i+1)%31-15) / 16
			}
		}
		return ins
	}
	check := func(ins []*tensor.Tensor, a backend.AttnAttrs) {
		t.Helper()
		if decodeAttention(ctx.WithBackend(native), ins, a) != nil {
			t.Fatal("expected ordinary kernel")
		}
		want, err := backend.Execute(ctx, backend.OpMHA, ins, a)
		if err != nil {
			t.Fatal(err)
		}
		got, err := backend.Execute(ctx.WithBackend(native), backend.OpMHA, ins, a)
		if err != nil {
			t.Fatal(err)
		}
		for i, x := range want[0].Storage().F32() {
			if math.Float32bits(got[0].Storage().F32()[i]) != math.Float32bits(x) {
				t.Fatalf("ordinary output differs at %d", i)
			}
		}
	}
	for i := range 3 {
		ins := makeInputs(1, keys)
		ins[i].Storage().F32()[7] = math.Float32frombits(0x7fc01573)
		check(ins, attrs)
	}
	ins := makeInputs(1, keys)
	ins[0].Storage().F32()[0], ins[1].Storage().F32()[0] = math.MaxFloat32, math.MaxFloat32
	extreme := decodeAttention(ctx.WithBackend(native), ins, attrs)
	if (extreme != nil) != (nativeAttentionWorkers(runtime.GOMAXPROCS(0)) > 0) || (extreme != nil && extreme.Storage().F32()[0] != ins[2].Storage().F32()[0]) {
		t.Fatal("finite float64 score overflowed in native attention")
	}
	ins = makeInputs(1, keys)
	a := attrs
	a.Scale = math.MaxFloat64
	check(ins, a)
	check(makeInputs(1, 1), attrs)
	check(makeInputs(2, keys), attrs)
	a = attrs
	a.Batch = 2
	check(makeInputs(2, 2*keys), a)
	ins = makeInputs(1, keys)
	var err error
	ins[1], err = tensor.New(tensor.F32, tensor.Shape{256, keys}).Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	check(ins, attrs)
}
