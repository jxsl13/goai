//go:build darwin && cgo

package metal_test

import (
	"errors"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
)

// Compare a partial tile, a window plus noncontiguous blocks, and the
// largest score table with a double-precision reference including sinks.
func TestSharedKV512(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	const dim, heads, stride = 512, 3, 1025
	sinks := []float32{-2, 3, 50}
	counts := []int{1, 31, 128, 131, 640, 1024}
	keys := make([]float32, 1024*dim)
	for i := range keys {
		keys[i] = float32(math.Sin(float64(i)*.047) + .2*math.Cos(float64(i)*.19))
	}
	q := make([]float32, len(counts)*heads*dim)
	for i := range q {
		q[i] = float32(math.Cos(float64(i)*.047) * .3)
	}
	ids := make([]uint32, len(counts)*stride)
	for row, n := range counts {
		ids[row*stride] = uint32(n)
		for j := range n {
			ids[row*stride+1+j] = uint32((j*37 + row) % 1024)
		}
	}
	got := make([]float32, len(q))
	dev := metal.Backend{}
	run := func() error { return dev.SharedKV512(got, q, keys[:128*dim], keys[128*dim:], sinks, ids, stride) }
	if err := run(); err != nil {
		if errors.Is(err, backend.ErrQuantUnsupported) && metal.DeviceName() != "Apple M2 Pro" {
			t.Skip("requires 32-lane SIMD groups")
		}
		t.Fatal(err)
	}
	for row, n := range counts {
		for h, sink := range sinks {
			start := (row*heads + h) * dim
			denom := math.Exp(float64(sink))
			want := make([]float64, dim)
			for j := range n {
				i := int(ids[row*stride+j+1])
				key := keys[i*dim:][:dim]
				var dot float64
				for d, k := range key {
					dot += float64(q[start+d]) * float64(k)
				}
				a := math.Exp(dot / math.Sqrt(dim))
				denom += a
				for d, k := range key {
					want[d] += float64(k) * a
				}
			}
			for d, v := range want {
				if !(math.Abs(float64(got[start+d])-v/denom) < 2e-5) {
					t.Fatalf("row=%d head=%d feature=%d got %g want %g", row, h, d, got[start+d], v/denom)
				}
			}
		}
	}
	for _, invalid := range []uint32{0, stride} {
		ids[0] = invalid
		if run() == nil {
			t.Fatalf("accepted count %d", invalid)
		}
	}
	ids[0], ids[1] = 1, 1024
	if run() == nil {
		t.Fatal("accepted out-of-bounds key")
	}
}
