//go:build blas && cgo && (darwin || linux)

package blas

import (
	"math"
	"runtime"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestPreparedDecodeAttention(t *testing.T) {
	old := runtime.GOMAXPROCS(1)
	defer runtime.GOMAXPROCS(old)
	const heads, kv, dim = 40, 2, 64
	cpu, _ := backend.Get(backend.CPU)
	native, _ := backend.Get(backend.BLAS)
	ctx := backend.NewContext().WithBackend(cpu)
	q := tensor.New(tensor.F32, tensor.Shape{1, heads * dim})
	for i := range q.Storage().F32() {
		q.Storage().F32()[i] = float32(math.Sin(float64(i + 1)))
	}
	makeRows := func(phase int) *tensor.Tensor {
		base := tensor.New(tensor.F32, tensor.Shape{644, kv*dim + 5})
		for i := range base.Storage().F32() {
			base.Storage().F32()[i] = float32(math.Sin(float64(i + phase)))
		}
		rows, err := base.Slice(0, 2, 642)
		if err != nil {
			t.Fatal(err)
		}
		view, err := rows.Slice(1, 2, 2+kv*dim)
		if err != nil {
			t.Fatal(err)
		}
		return view
	}
	keys, values := makeRows(3), makeRows(7)
	var storage attentionCache
	for _, n := range []int{32, 65, 194, 327, 513, 31, 640} {
		k, err := keys.Slice(0, 0, n)
		if err != nil {
			t.Fatal(err)
		}
		v, err := values.Slice(0, 0, n)
		if err != nil {
			t.Fatal(err)
		}
		ins := []*tensor.Tensor{q, k, v}
		a := backend.AttnAttrs{Heads: heads, KVHeads: kv, ALiBi: true, Scale: -.7}
		if n == 513 {
			a.Window = 300
		}
		got := decodeAttentionWithCache(ctx.WithBackend(native), ins, a, &storage)
		if got == nil {
			t.Fatalf("native cache declined %d rows", n)
		}
		ref, err := backend.Execute(ctx, backend.OpMHA, ins, a)
		if err != nil {
			t.Fatal(err)
		}
		for j, want := range ref[0].Storage().F32() {
			if diff := math.Abs(float64(got.Storage().F32()[j] - want)); !(diff <= 2e-5) {
				t.Fatalf("rows %d feature %d difference %g", n, j, diff)
			}
		}
		if storage.rows != n || storage.capacity < n-storage.first {
			t.Fatal("incorrect packed row count")
		}
		for h := range kv {
			for _, row := range []int{storage.first, n - 1} {
				for j := range dim {
					off := (h*storage.capacity+row-storage.first)*dim + j
					if storage.k[off] != k.AtF64(row, h*dim+j) || storage.v[off] != v.AtF64(row, h*dim+j) {
						t.Fatal("incorrect cached feature")
					}
				}
			}
		}
	}
	// A nonfinite row outside the visible window does not contribute.
	keys.SetF64(math.NaN(), 3, 0)
	var invalid attentionCache
	in := []*tensor.Tensor{q, keys, values}
	a := backend.AttnAttrs{Heads: heads, KVHeads: kv, Window: 32}
	if decodeAttentionWithCache(ctx.WithBackend(native), in, a, &invalid) == nil {
		t.Fatal("masked nonfinite row declined")
	}
	if invalid.first != keys.Shape()[0]-32 || invalid.capacity > 64 {
		t.Fatalf("packed %d rows from %d for a 32-row window", invalid.capacity, invalid.first)
	}
	a.Window = 0
	if decodeAttentionWithCache(ctx.WithBackend(native), in, a, &invalid) != nil {
		t.Fatal("accepted visible nonfinite row")
	}
}

func TestPreparedStateIsPrivate(t *testing.T) {
	native, _ := backend.Get(backend.BLAS)
	ctx := backend.NewContext().WithBackend(native)
	q := tensor.New(tensor.F32, tensor.Shape{1, 256})
	k := tensor.New(tensor.F32, tensor.Shape{129, 64})
	v := tensor.New(tensor.F32, k.Shape())
	for _, value := range []float32{2, -3} {
		for i := range v.Storage().F32() {
			v.Storage().F32()[i] = value
		}
		attend := ctx.NewAppendOnlyAttention(tensor.F32)
		got, err := attend(q, k, v, backend.AttnAttrs{Heads: 4, KVHeads: 1})
		if err != nil || got.AtF64(0, 0) != float64(value) {
			t.Fatalf("fresh history: %v, %v", got, err)
		}
	}
}

type cacheRouteObserver struct {
	backend.Backend
	calls int
}

func (p *cacheRouteObserver) BeforeRoutedKernel(dst backend.Backend, op backend.Op, in []*tensor.Tensor, attrs backend.Attrs) {
	if dst.Name() == backend.BLAS && op == backend.OpMHA && len(in) == 3 {
		p.calls++
	}
}

type cacheTestRecorder struct{}

func (cacheTestRecorder) Record(backend.Op, []*tensor.Tensor, []*tensor.Tensor, backend.Attrs) {}

func TestPreparedKernelRespectsRoutingAndRecording(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	source := &cacheRouteObserver{Backend: cpu}
	ctx := backend.NewContext().WithBackend(source)
	if ctx.NewAppendOnlyAttention(tensor.F32) != nil {
		t.Fatal("ordinary CPU unexpectedly prepared a cache")
	}
	ctx = ctx.WithOpBackend(backend.OpMHA, backend.BLAS)
	if ctx.WithRecorder(cacheTestRecorder{}).NewAppendOnlyAttention(tensor.F32) != nil {
		t.Fatal("prepared a recording context")
	}
	if ctx.NewAppendOnlyAttention(tensor.F64) != nil {
		t.Fatal("prepared an unsupported dtype")
	}
	call := ctx.NewAppendOnlyAttention(tensor.F32)
	q := tensor.New(tensor.F32, tensor.Shape{1, 256})
	k := tensor.New(tensor.F32, tensor.Shape{16, 64})
	if _, err := call(q, k, k, backend.AttnAttrs{Heads: 4, KVHeads: 1}); err != nil || source.calls != 1 {
		t.Fatalf("route notifications %d, err %v", source.calls, err)
	}
	if _, err := call(q, nil, k, backend.AttnAttrs{}); err == nil || source.calls != 1 {
		t.Fatal("invalid tensors reached the prepared backend")
	}
}

func TestPackedSlidingWindowRetainsBoundedRows(t *testing.T) {
	const width, window = 12, 23
	k, v := tensor.New(tensor.F32, tensor.Shape{400, width}), tensor.New(tensor.F32, tensor.Shape{400, width})
	for i := range k.Storage().F32() {
		k.Storage().F32()[i] = float32(i + 1)
		v.Storage().F32()[i] = -float32(i + 1)
	}
	k.SetF64(math.Inf(1), 5, 0)
	var c attentionCache
	for n := window; n <= 400; n++ {
		keys, _ := k.Slice(0, 0, n)
		values, _ := v.Slice(0, 0, n)
		start := n - window
		if !c.update(keys, values, 3, 4, start) {
			t.Fatal("cache update failed")
		}
		if c.first > start || c.capacity > 3*window || (c.lastInvalid > start) != (start <= 5) {
			t.Fatalf("rows %d start %d, base %d capacity %d last invalid %d", n, start, c.first, c.capacity, c.lastInvalid)
		}
		for h := range 3 {
			for _, row := range []int{start, n - 1} {
				for j := range 4 {
					at := (h*c.capacity+row-c.first)*4 + j
					if c.k[at] != k.AtF64(row, h*4+j) || c.v[at] != v.AtF64(row, h*4+j) {
						t.Fatal("window compaction lost a visible component")
					}
				}
			}
		}
	}
	if !c.update(k, v, 3, 4, 0) || c.first != 0 || c.lastInvalid != 6 {
		t.Fatal("growing the window failed to restore the earlier rows")
	}
}

func TestPreparedShortLinuxArmGroupUsesOrdinaryAttention(t *testing.T) {
	if runtime.GOOS != "linux" || runtime.GOARCH != "arm64" {
		t.Skip("Linux Arm short-group dispatch")
	}
	old := runtime.GOMAXPROCS(1)
	defer runtime.GOMAXPROCS(old)
	cpu, _ := backend.Get(backend.CPU)
	native, _ := backend.Get(backend.BLAS)
	q := tensor.New(tensor.F32, tensor.Shape{1, 16 * 64})
	k := tensor.New(tensor.F32, tensor.Shape{32, 2 * 64})
	v := tensor.New(tensor.F32, k.Shape())
	for j := range v.Storage().F32() {
		v.Storage().F32()[j] = float32(j%31) / 31
	}
	in := []*tensor.Tensor{q, k, v}
	a := backend.AttnAttrs{Heads: 16, KVHeads: 2}
	ctx := backend.NewContext().WithBackend(cpu)
	if decodeAttentionWithCache(ctx.WithBackend(native), in, a, new(attentionCache)) != nil {
		t.Fatal("short group used the native kernel")
	}
	want, err := backend.Execute(ctx, backend.OpMHA, in, a)
	if err != nil {
		t.Fatal(err)
	}
	got, err := ctx.WithOpBackend(backend.OpMHA, backend.BLAS).NewAppendOnlyAttention(tensor.F32)(q, k, v, a)
	if err != nil {
		t.Fatal(err)
	}
	for j, x := range want[0].Storage().F32() {
		if math.Float32bits(x) != math.Float32bits(got.Storage().F32()[j]) {
			t.Fatalf("fallback feature %d differs", j)
		}
	}
}
