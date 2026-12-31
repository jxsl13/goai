package routerloss

import (
	"math"
	"sync"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestFoldRowsOrdered(t *testing.T) {
	for _, width := range []int{1, 15, 16, 17, 32, 64, 128, 256} {
		for _, rows := range []int{1, 7, 8, 127, 128, 129, 513} {
			src := make([]float64, width*rows)
			guard := make([]float64, width+2)
			guard[0], guard[width+1] = 7, 9
			got := guard[1 : width+1]
			want := make([]float64, width)
			for j := range got {
				got[j] = float64(j+1) / 11
				want[j] = got[j]
			}
			for i := range src {
				src[i] = float64((i*71)%251) / 257
				if i%7 == 0 {
					src[i] = 1e-14
				}
				want[i%width] += src[i]
			}
			foldRows(got, src)
			if guard[0] != 7 || guard[width+1] != 9 {
				t.Fatal("overwrote accumulator guard")
			}
			for j, v := range got {
				if math.Float64bits(v) != math.Float64bits(want[j]) {
					t.Fatalf("rows %d width %d expert %d got %g want %g", rows, width, j, v, want[j])
				}
			}
		}
	}
}

func TestProbabilityTileReuse(t *testing.T) {
	const rows, width = 4099, 128
	buf := acquireTile(tileSize)
	for i := range buf {
		buf[i] = math.NaN()
	}
	releaseTile(buf)
	x := tensor.New(tensor.F32, tensor.Shape{rows, width})
	ids := tensor.New(tensor.F32, tensor.Shape{rows})
	for i := range x.Numel() {
		x.Storage().F32()[i] = float32(i%53) / 27
	}
	for i := range rows {
		ids.Storage().F32()[i] = float32(i % width)
	}
	cfg := Config{Balance: true, Z: true, Alpha: 0.01, Coeff: 0.001, Loss: true, Gradient: true, Seed: 1}
	loss, dx, err := cfg.Run(x, ids)
	if err != nil {
		t.Fatal(err)
	}
	if math.IsNaN(loss.AtF64()) {
		t.Fatal("stale tile data entered loss")
	}
	// Concurrent calls must own disjoint buffers, even for the short last tile.
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() {
			y, g, e := cfg.Run(x, ids)
			if e != nil {
				t.Error(e)
				return
			}
			if loss.AtF64() != y.AtF64() {
				t.Error("unstable loss")
			}
			for i, v := range dx.Storage().F32() {
				if g.Storage().F32()[i] != v {
					t.Errorf("gradient mismatch at %d", i)
					return
				}
			}
		})
	}
	wg.Wait()
}
