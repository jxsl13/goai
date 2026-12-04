//go:build q8k && cgo && (arm64 || amd64) && (darwin || linux)

package cpuq8k

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestProjectionParkingUsesVisibleDecodeWork(t *testing.T) {
	q := tensor.New(tensor.F32, tensor.Shape{1, 2048})
	k := tensor.New(tensor.F32, tensor.Shape{1024, 64})
	for _, tc := range []struct {
		keys, window int
		want         bool
	}{
		{0, 0, false}, {255, 0, false}, {256, 0, true}, {1024, 255, false}, {1024, 256, true}, {1024, 1, false},
	} {
		view, err := k.Slice(0, 0, tc.keys)
		if err != nil {
			t.Fatal(err)
		}
		ins := []*tensor.Tensor{q, view, view}
		if got := shouldParkForAttention(ins, backend.AttnAttrs{Window: tc.window}); got != tc.want {
			t.Fatalf("%d keys, window %d: park=%t, want %t", tc.keys, tc.window, got, tc.want)
		}
	}
	prefill := tensor.New(tensor.F32, tensor.Shape{2, 2048})
	if shouldParkForAttention([]*tensor.Tensor{prefill, k, k}, nil) || shouldParkForAttention(nil, nil) {
		t.Fatal("only a single query can request a park")
	}
}

func TestResidentProviderOrdinaryAttention(t *testing.T) {
	p, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		t.Skip("requires native quantized projections")
	}
	cpu, _ := backend.Get(backend.CPU)
	if _, ok := p.Kernel(backend.OpMHA, tensor.F32); !ok {
		t.Fatal("missing float32 attention delegation")
	}
	if _, ok := p.Kernel(backend.OpMHA, tensor.F64); ok {
		t.Fatal("unexpected float64 delegation")
	}
	ins := []*tensor.Tensor{tensor.New(tensor.F32, tensor.Shape{1, 2048}), tensor.New(tensor.F32, tensor.Shape{259, 256}), tensor.New(tensor.F32, tensor.Shape{259, 256})}
	for j, x := range ins {
		for i := range x.Storage().F32() {
			x.Storage().F32()[i] = float32((i*37+j)%127-64) / 32
		}
	}
	ctx := backend.NewContext().WithBackend(cpu)
	for _, window := range []int{0, 17} {
		attrs := backend.AttnAttrs{Heads: 32, KVHeads: 4, ALiBi: true, Window: window}
		want, err := backend.Execute(ctx, backend.OpMHA, ins, attrs)
		if err != nil {
			t.Fatal(err)
		}
		routed := ctx.WithBackend(p)
		if window != 0 {
			routed = routed.WithOpBackend(backend.OpMHA, backend.CPUQ8K)
		}
		got, err := backend.Execute(routed, backend.OpMHA, ins, attrs)
		if err != nil {
			t.Fatal(err)
		}
		for i, x := range want[0].Storage().F32() {
			if math.Float32bits(x) != math.Float32bits(got[0].Storage().F32()[i]) {
				t.Fatalf("window %d, output %d differs", window, i)
			}
		}
	}
}

func TestProjectionParkingAfterOverlappingRequests(t *testing.T) {
	var pool workerPool
	const limit = 4
	pool.enter(limit)
	pool.enter(limit)
	pool.leave()
	pool.leave()
	if pool.parkDelay == 0 {
		t.Fatal("overlap immediately allowed a park")
	}
	initial := pool.parkDelay
	for i := range initial {
		pool.enter(limit)
		pool.leave()
		if pool.parkDelay != initial-i-1 {
			t.Fatalf("unshared product %d left delay %d", i, pool.parkDelay)
		}
	}
}
