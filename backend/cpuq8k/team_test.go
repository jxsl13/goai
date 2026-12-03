//go:build q8k && cgo && (arm64 || amd64) && (darwin || linux)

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
	if len(pool.groups) != 0 || pool.refs != 2 {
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
		if len(pool.groups) != 1 || pool.groups[0].width != width {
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
	if pool.refs != 1 || len(pool.groups) != 1 {
		t.Fatal("closing one handle released the shared team")
	}
	out, err := products[1].weight.QMatMul(x)
	if err != nil || !slices.Equal(out.Storage().F32(), products[1].want) {
		t.Fatal("surviving weight failed")
	}
	if err := products[1].weight.Close(); err != nil {
		t.Fatal(err)
	}
	if pool.refs != 0 || len(pool.groups) != 0 {
		t.Fatal("last handle retained native workers")
	}
}

func TestBusyGroupsAndChangingLimits(t *testing.T) {
	p := &workerPool{limit: 4, groupLimit: 2}
	p.acquire()
	defer p.release()
	first, second := p.borrow(4, 2), p.borrow(4, 2)
	if first == nil || second == nil || first == second || p.borrow(4, 2) != nil {
		t.Fatal("did not bound simultaneous groups")
	}
	if p.borrow(2, 2) != nil {
		t.Fatal("started another group while reducing the limit")
	}
	p.put(first)
	p.put(second)
	next := p.borrow(2, 2)
	if next == nil || len(p.groups) != 1 {
		t.Fatal("did not retire excess idle helpers")
	}
	p.put(next)
	larger := p.borrow(4, 4)
	if larger == nil || larger.width != 4 || len(p.groups) != 1 {
		t.Fatal("did not replace smaller group")
	}
	p.put(larger)
}
