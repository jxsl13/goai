//go:build goexperiment.simd

package cpu

import (
	"math"
	"runtime"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestAppendOnlyGroupedKeys(t *testing.T) {
	ctx := backend.NewContext().WithBackend(std)
	attend := ctx.NewAppendOnlyAttention(tensor.F32)
	if attend == nil || ctx.NewAppendOnlyAttention(tensor.F64) != nil {
		t.Fatal("unexpected prepared attention support")
	}
	const width, rows = 2048, 2580
	k := tensor.New(tensor.F32, tensor.Shape{rows, width})
	v := tensor.New(tensor.F32, k.Shape())
	q := tensor.New(tensor.F32, tensor.Shape{1, 2 * width})
	for n, x := range []*tensor.Tensor{q, k, v} {
		state := uint32(n + 1)
		for i := range x.Storage().F32() {
			state = 1664525*state + 1013904223
			x.Storage().F32()[i] = float32(state>>8)/(1<<23) - 1
		}
	}
	var first *tensor.Tensor
	var snapshot []float32
	check := func(n, heads, window int) {
		t.Helper()
		keys, err := k.Slice(0, 0, n)
		if err != nil {
			t.Fatal(err)
		}
		vals, err := v.Slice(0, 0, n)
		if err != nil {
			t.Fatal(err)
		}
		attrs := backend.AttnAttrs{Heads: heads, KVHeads: width / (q.Shape()[1] / heads), Causal: true, Window: window, ALiBi: true}
		expect, err := backend.Execute(ctx, backend.OpMHA, []*tensor.Tensor{q, keys, vals}, attrs)
		if err != nil {
			t.Fatal(err)
		}
		got, err := attend(q, keys, vals, attrs)
		if err != nil {
			t.Fatal(err)
		}
		for i, x := range expect[0].Storage().F32() {
			if math.Float32bits(x) != math.Float32bits(got.Storage().F32()[i]) {
				t.Fatalf("rows %d heads %d window %d: different output at %d", n, heads, window, i)
			}
		}
		if first == nil {
			first = got
			snapshot = append([]float32(nil), got.Storage().F32()...)
		}
	}
	check(2048, 16, 0)
	check(2049, 16, 0)
	check(rows, 16, 0) // Grow beyond the initial reserve.
	check(rows, 32, 0) // Same row width, different head geometry.
	check(8, 16, 3)    // Truncate through an ordinary sliding-window call.
	for i := range k.Storage().F32()[8*width:] {
		k.Storage().F32()[8*width+i] *= -1
	}
	check(2051, 16, 0)
	check(2052, 16, 127)
	k.Storage().F32()[2052*width] = math.Float32frombits(0x7fc01234)
	check(2053, 16, 0) // Exceptional scores replay the ordinary kernel.
	// Exercise four query heads per KV head across a block boundary.
	previous := runtime.GOMAXPROCS(1)
	t.Cleanup(func() { runtime.GOMAXPROCS(previous) })
	wider := tensor.New(tensor.F32, tensor.Shape{1, 4 * width})
	dst := wider.Storage().F32()
	copy(dst, q.Storage().F32())
	copy(dst[len(dst)/2:], q.Storage().F32())
	// Start a separate sequence with all finite keys.
	k.Storage().F32()[2052*width] = 0
	q = wider
	attend = ctx.NewAppendOnlyAttention(tensor.F32)
	check(2053, 32, 0)
	for i, x := range snapshot {
		if math.Float32bits(x) != math.Float32bits(first.Storage().F32()[i]) {
			t.Fatal("a later call changed an earlier output")
		}
	}
}

func TestGroupedKeyCacheKeepsCompletedBlocks(t *testing.T) {
	const dim, heads = 64, 2
	const width = dim * heads
	src := make([]float32, 800*width)
	for i := range src {
		src[i] = float32(i)
	}
	g := mhaGeo{dk: dim, kvDM: width}
	var c groupedKeyCache
	var addresses []*float32
	for _, rows := range []int{11, 255, 256, 257, 800} {
		g.sk = rows
		blocks := c.update(src, g)
		if len(blocks) != (rows+decodeKeyBlockRows-1)/decodeKeyBlockRows {
			t.Fatalf("%d rows: unexpected block count %d", rows, len(blocks))
		}
		for i, block := range blocks {
			if i == len(addresses) {
				addresses = append(addresses, &block[0])
			} else if addresses[i] != &block[0] {
				t.Fatalf("growth relocated block %d", i)
			}
			first := i * decodeKeyBlockRows
			for j := range min(decodeKeyBlockRows, rows-first) {
				for h := range heads {
					from := (first+j)*width + h*dim
					to := (h*decodeKeyBlockRows + j) * dim
					if !slices.Equal(block[to:to+dim], src[from:from+dim]) {
						t.Fatalf("rows %d offset %d head %d: different key", rows, first+j, h)
					}
				}
			}
		}
	}
}
