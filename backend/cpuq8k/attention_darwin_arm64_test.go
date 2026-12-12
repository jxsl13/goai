//go:build cgo && !goexperiment.simd

package cpuq8k

import (
	"fmt"
	"math"
	"runtime"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func nativeAttentionTestProvider(t *testing.T) *groupedProvider {
	t.Helper()
	b, _ := backend.Get(backend.CPUQ8K)
	registered, ok := b.(*groupedProvider)
	if !ok || runtime.GOMAXPROCS(0) < 2 {
		t.Skip("requires a native attention worker group")
	}
	p := *registered.provider
	p.pool = &workerPool{
		limit:      registered.pool.limit,
		groupLimit: registered.pool.groupLimit,
	}
	p.pool.resize(min(runtime.GOMAXPROCS(0), p.pool.limit))
	t.Cleanup(func() { p.pool.resize(0) })
	return &groupedProvider{&p}
}

func TestNativeAppendAttentionMatchesCPU(t *testing.T) {
	p := nativeAttentionTestProvider(t)
	cpu, _ := backend.Get(backend.CPU)
	attrs := backend.AttnAttrs{Heads: 32, KVHeads: 4, Causal: true}

	for seed := range 3 {
		t.Run(fmt.Sprint(seed), func(t *testing.T) {
			t.Parallel()
			ctx := backend.NewContext().WithBackend(p)
			ref := ctx.WithBackend(cpu).NewAppendOnlyAttention(tensor.F32)
			into, ok := p.NewAppendOnlyAttentionInto(tensor.F32)
			if !ok || ref == nil {
				t.Fatal("missing append-only attention")
			}
			q := tensor.Randn(tensor.F32, uint64(seed+1), tensor.Shape{1, 2048})
			k := tensor.Randn(tensor.F32, uint64(seed+4), tensor.Shape{1057, 256})
			v := tensor.Randn(tensor.F32, uint64(seed+7), tensor.Shape{1057, 256})
			dst := tensor.New(tensor.F32, q.Shape())
			sameBits := func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }
			for _, tc := range []struct{ keys, window int }{
				{127, 0}, {128, 0}, {259, 0}, {513, 0}, {1057, 0}, {1057, 513},
			} {
				a := attrs
				a.Window = tc.window
				kv, err := k.Slice(0, 0, tc.keys)
				if err != nil {
					t.Fatal(err)
				}
				vv, err := v.Slice(0, 0, tc.keys)
				if err != nil {
					t.Fatal(err)
				}
				want, err := ref(q, kv, vv, a)
				if err != nil {
					t.Fatal(err)
				}
				if err := into(ctx, []*tensor.Tensor{q, kv, vv}, []*tensor.Tensor{dst}, a); err != nil {
					t.Fatal(err)
				}
				if !slices.EqualFunc(dst.Storage().F32(), want.Storage().F32(), sameBits) {
					t.Fatalf("%d keys with window %d changed attention bits", tc.keys, tc.window)
				}
			}
		})
	}
}

func TestNativeAttentionRowsJoinAfterPanic(t *testing.T) {
	p := nativeAttentionTestProvider(t)
	var visited [16]bool
	defer func() {
		if got := recover(); got != &visited {
			t.Fatalf("got panic %v, want the callback panic", got)
		}
		for i, ok := range visited {
			if !ok {
				t.Fatalf("row %d had unfinished work at the join", i)
			}
		}
	}()
	p.RunAppendAttentionRows(len(visited), true, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			visited[i] = true
		}
		if lo == 0 {
			panic(&visited)
		}
	})
}
