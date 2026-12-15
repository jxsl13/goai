//go:build cgo && (arm64 || amd64) && (darwin || linux)

package cpuq8k

import (
	"runtime"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestSharedWorkers(t *testing.T) {
	if _, ok := backend.Get(backend.CPUQ8K); !ok {
		t.Skip("requires vector kernel")
	}
	prev := runtime.GOMAXPROCS(1)
	defer runtime.GOMAXPROCS(prev)
	const rows, cols = 520, 512
	pool := &workerPool{limit: 4}
	p := provider{pool: pool}
	matrix := tensor.New(tensor.F32, tensor.Shape{rows, cols})
	for i := range matrix.Storage().F32() {
		matrix.Storage().F32()[i] = float32(i%101-47) / 32
	}
	x := tensor.New(tensor.F32, tensor.Shape{1, cols})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = float32(i%23-10) / 8
	}
	type product struct {
		weight backend.ResidentWeight
		want   []float32
	}
	var products []product
	for _, qt := range []gguf.QuantType{gguf.Q4_K, gguf.Q6_K} {
		raw, err := gguf.Quantize(matrix, qt)
		if err != nil {
			t.Fatal(err)
		}
		resident, err := p.UploadQuant(raw, uint32(qt), rows, cols)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = resident.Close() })
		out, err := resident.QMatMul(x)
		if err != nil {
			t.Fatal(err)
		}
		products = append(products, product{resident, slices.Clone(out.Storage().F32())})
	}
	if pool.team != nil || pool.refs != 2 {
		t.Fatal("unexpected state before parallel use")
	}
	for _, width := range []int{2, 4, 3, 4, 2} {
		runtime.GOMAXPROCS(width)
		var jobs sync.WaitGroup
		for i := range 6 {
			target := products[i%len(products)]
			jobs.Go(func() {
				for range 8 {
					out, err := target.weight.QMatMul(x)
					if err != nil {
						t.Error(err)
						return
					}
					if !slices.Equal(out.Storage().F32(), target.want) {
						t.Error("multi-worker result changed")
						return
					}
				}
			})
		}
		jobs.Wait()
		// After saturated traffic, the first unshared call drains the busy
		// period and the next call installs the current native width.
		for range 2 {
			out, err := products[0].weight.QMatMul(x)
			if err != nil || !slices.Equal(out.Storage().F32(), products[0].want) {
				t.Fatal("unshared projection failed")
			}
		}
		if pool.team == nil || pool.width != width {
			t.Fatalf("wrong group for width %d", width)
		}
		// Workers can park between operations; the next publication must wake them.
		time.Sleep(2 * time.Millisecond)
	}
	for range 2 {
		if err := products[0].weight.Close(); err != nil {
			t.Fatal(err)
		}
	}
	if pool.refs != 1 || pool.team == nil {
		t.Fatal("closing one handle released the shared team")
	}
	out, err := products[1].weight.QMatMul(x)
	if err != nil || !slices.Equal(out.Storage().F32(), products[1].want) {
		t.Fatal("surviving weight failed")
	}
	if err := products[1].weight.Close(); err != nil {
		t.Fatal(err)
	}
	if pool.refs != 0 || pool.team != nil {
		t.Fatal("last handle retained native workers")
	}
}

func TestCloseWithActiveReaders(t *testing.T) {
	if _, ok := backend.Get(backend.CPUQ8K); !ok {
		t.Skip("requires vector kernel")
	}
	prev := runtime.GOMAXPROCS(4)
	defer runtime.GOMAXPROCS(prev)
	pool := &workerPool{limit: 4, groupLimit: 2}
	const n, k = 512, 1024
	owner := &provider{pool: pool}
	h, err := owner.UploadQuant(make([]byte, n*(k/256)*144), uint32(gguf.Q4_K), n, k)
	if err != nil {
		t.Fatal(err)
	}
	w := h.(*weight)
	if !w.SupportsHostExpertRow(owner, n, k) || w.SupportsHostExpertRow(owner, n+1, k) ||
		w.SupportsHostExpertRow(&provider{pool: &workerPool{}}, n, k) {
		t.Fatal("expected only the original pool and dimensions to match")
	}
	x := tensor.New(tensor.F32, tensor.Shape{1, k})
	var jobs, ready sync.WaitGroup
	ready.Add(6)
	for range 6 {
		jobs.Go(func() {
			if _, err := h.QMatMul(x); err != nil {
				t.Error(err)
				ready.Done()
				return
			}
			ready.Done()
			for {
				if !w.SupportsHostExpertRow(owner, n, k) {
					return
				}
				if _, err := h.QMatMul(x); err != nil {
					return
				}
			}
		})
	}
	ready.Wait()
	if err := h.Close(); err != nil {
		t.Fatal(err)
	}
	jobs.Wait()
	if w.SupportsHostExpertRow(owner, n, k) {
		t.Fatal("closed weight reported a live host binding")
	}
	if pool.team != nil || pool.refs != 0 {
		t.Fatal("closed weight retained workers")
	}
}

func TestSaturatedProjections(t *testing.T) {
	p := new(workerPool)
	if !p.enter(2) || p.enter(2) {
		t.Fatal("overlapping callers did not use the Go scheduler at capacity")
	}
	p.leave()
	p.leave()
	if p.enter(2) {
		t.Fatal("first unshared projection failed to drain the busy period")
	}
	p.leave()
	if !p.enter(2) {
		t.Fatal("lone caller did not resume native dispatch")
	}
	p.leave()
}

func TestDecodeWidth(t *testing.T) {
	const mib = 1 << 20
	pool := workerPool{limit: 8, groupLimit: 4, groupCacheBytes: 16 * mib}
	for _, tc := range []struct {
		limit int
		bytes uint64
		want  int
	}{
		{8, 4*mib - 1, 4},
		{8, 4 * mib, 8},
		{6, 9 * mib, 6},
		{2, 9 * mib, 2},
		{2, mib, 2},
	} {
		if got := pool.decodeWidth(tc.limit, tc.bytes); got != tc.want {
			t.Errorf("limit %d, packed bytes %d: got %d workers, want %d", tc.limit, tc.bytes, got, tc.want)
		}
	}
	pool.groupCacheBytes = 0
	if got := pool.decodeWidth(8, 32*mib); got != 4 {
		t.Errorf("unknown cache size: got %d workers, want 4", got)
	}
	pool.groupLimit = 0
	if got := pool.decodeWidth(8, mib); got != 8 {
		t.Errorf("no cluster limit: got %d workers, want 8", got)
	}
}
