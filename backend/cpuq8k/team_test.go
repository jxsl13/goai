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
		if pool.width != width || pool.team == nil {
			t.Fatalf("team width %d, want %d", pool.width, width)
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
	if pool.refs != 0 || pool.team != nil || pool.width != 0 {
		t.Fatal("last handle retained native workers")
	}
}
