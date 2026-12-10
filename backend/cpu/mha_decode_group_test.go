//go:build goexperiment.simd && (arm64 || amd64)

package cpu

import (
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestGroupedDecodeMatchesOrdinary(t *testing.T) {
	if !groupedDecodeAvailable {
		t.Skip("requires a supported SIMD backend")
	}
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	rng := rand.New(rand.NewPCG(49171, 2327))
	for _, tc := range []struct {
		heads, kv, keys, window, width int
		slopes                         bool
	}{
		{4, 1, 1, 0, 64, false}, {8, 2, 7, 0, 64, false}, {8, 1, 16, 5, 64, true}, {32, 4, 19, 0, 64, false},
		{32, 4, 33, 8, 64, true}, {16, 1, 65, 0, 64, true}, {12, 3, 127, 0, 64, false}, {32, 4, 256, 97, 64, true},
		{4, 1, 513, 0, 64, false}, {32, 4, 1024, 0, 64, false}, {32, 4, 2048, 31, 64, true},
		{8, 2, 33, 5, 128, true}, {16, 2, 128, 0, 128, false},
		{16, 2, 127, 0, 192, false}, {4, 1, 17, 9, 192, true},
		{8, 1, 65, 17, 256, true}, {16, 2, 513, 0, 256, false},
		{16, 8, 1063, 1025, 256, true},
		{9, 3, 17, 0, 64, false}, {4, 2, 17, 0, 64, false}, {8, 4, 129, 97, 128, true},
		{18, 3, 257, 0, 192, true}, {16, 8, 128, 0, 256, false},
		{8, 2, 2051, 2049, 128, true}, {4, 1, 2048, 0, 256, false},
	} {
		t.Run(fmt.Sprint(tc), func(t *testing.T) {
			dk := tc.width
			if runtime.GOARCH == "arm64" && tc.keys >= 2048 && dk >= 128 {
				previous := runtime.GOMAXPROCS(tc.heads / 2)
				t.Cleanup(func() { runtime.GOMAXPROCS(previous) })
			} else if runtime.GOARCH == "amd64" && dk > groupedDecodeTile {
				// Exercise the AVX2 path with a worker budget covered by its head groups.
				previous := runtime.GOMAXPROCS(tc.heads / 4)
				t.Cleanup(func() { runtime.GOMAXPROCS(previous) })
			}
			dm, kvDM := tc.heads*dk, tc.kv*dk
			matrix := func(n, width int) *tensor.Tensor {
				// Slice and transpose so neither gathering nor an offset can
				// accidentally change which keys a query reads.
				base := tensor.New(tensor.F32, tensor.Shape{width + 2, n + 3})
				v, err := base.Slice(0, 1, width+1)
				if err != nil {
					t.Fatal(err)
				}
				v, err = v.Slice(1, 2, n+2)
				if err != nil {
					t.Fatal(err)
				}
				v, err = v.Transpose(0, 1)
				if err != nil {
					t.Fatal(err)
				}
				for i := range n {
					for j := range width {
						v.SetF64(math.Ldexp(2*rng.Float64()-1, (i+3*j)%13-6), i, j)
					}
				}
				return v
			}
			q, k, v := matrix(1, dm), matrix(tc.keys, kvDM), matrix(tc.keys, kvDM)
			attrs := backend.AttnAttrs{Heads: tc.heads, KVHeads: tc.kv, Causal: true, Scale: .8125, Window: tc.window, ALiBi: tc.slopes}
			g := mhaGeo{sq: 1, sk: tc.keys, dm: dm, dk: dk, kvDM: kvDM, heads: tc.heads, rep: tc.heads / tc.kv,
				off: tc.keys - 1, window: tc.window, causal: true, scale: attrs.Scale / math.Sqrt(float64(dk))}
			if tc.slopes {
				g.slopes = backend.ALiBiSlopes(tc.heads)
			}
			qf, kf, vf := q.Contiguous().Storage().F32(), k.Contiguous().Storage().F32(), v.Contiguous().Storage().F32()
			want := make([]float32, dm)
			mhaFwd(qf, kf, vf, want, g)
			buffer := make([]float32, dm+2)
			buffer[0], buffer[dm+1] = 123, -123
			grouped := groupedDecodeF32(qf, kf, vf, buffer[1:dm+1], g, nil)
			wantGrouped := g.rep%4 == 0 || runtime.GOARCH == "arm64" && g.rep%2 == 0
			if grouped != wantGrouped {
				t.Fatalf("grouped kernel selected = %t, want %t", grouped, wantGrouped)
			}
			if buffer[0] != 123 || buffer[dm+1] != -123 {
				t.Fatal("overwrote output guard")
			}
			got, err := backend.Execute(ctx, backend.OpMHA, []*tensor.Tensor{q, k, v}, attrs)
			if err != nil {
				t.Fatal(err)
			}
			results := [][]float32{got[0].Storage().F32()}
			if grouped {
				results = append(results, buffer[1:dm+1])
			}
			for _, values := range results {
				for i, x := range values {
					if math.Float32bits(x) != math.Float32bits(want[i]) {
						t.Fatalf("element %d = %08x, want %08x", i, math.Float32bits(x), math.Float32bits(want[i]))
					}
				}
			}
		})
	}
}

func TestGroupedDecodeExceptionalValues(t *testing.T) {
	if !groupedDecodeAvailable {
		t.Skip("requires SIMD")
	}
	p, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(p)
	const heads, kv, dk, keys = 8, 2, 64, 5
	g := mhaGeo{sq: 1, sk: keys, dm: heads * dk, dk: dk, kvDM: kv * dk, heads: heads, rep: heads / kv, off: keys - 1, scale: 1.0 / 8}
	inputs := []*tensor.Tensor{tensor.New(tensor.F32, tensor.Shape{1, g.dm}), tensor.New(tensor.F32, tensor.Shape{keys, g.kvDM}), tensor.New(tensor.F32, tensor.Shape{keys, g.kvDM})}
	for _, which := range []int{0, 1, 2} {
		for n, x := range inputs {
			for i := range x.Storage().F32() {
				x.Storage().F32()[i] = float32((13*i+7*n)%31-15) / 16
			}
		}
		s := inputs[which].Storage().F32()
		for i, bits := range []uint32{0x80000000, 1, 0x7f800000, 0xff800000, 0x7fc01234, 0x7fc09555} {
			s[i*17] = math.Float32frombits(bits)
		}
		want := make([]float32, g.dm)
		mhaFwd(inputs[0].Storage().F32(), inputs[1].Storage().F32(), inputs[2].Storage().F32(), want, g)
		out, err := backend.Execute(ctx, backend.OpMHA, inputs, backend.AttnAttrs{Heads: heads, KVHeads: kv})
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range out[0].Storage().F32() {
			if math.Float32bits(v) != math.Float32bits(want[i]) {
				t.Fatalf("input %d output %d = %08x, want %08x", which, i, math.Float32bits(v), math.Float32bits(want[i]))
			}
		}
	}
}
