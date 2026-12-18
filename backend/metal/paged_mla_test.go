//go:build darwin && cgo

package metal_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/internal/bench"
	"github.com/jxsl13/goai/tensor"
)

// Compare a single paged dispatch with independent contiguous sequences.
// Slots are out of order, cross slab boundaries and have different lengths.
func TestPagedMLADecode(t *testing.T) {
	requireMetalProfile(t)
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro")
	}
	const heads, rank, rope, nope = 16, 512, 64, 128
	const width = rank + rope
	const rows, stride = 4, 4
	const qdim = heads * (nope + rope)
	const scale = 1.0 / 24
	states := []uint32{2, 32, 1, 0, 3, 111, 0, 63}
	data := func(n int, seed uint64) []float32 { return bench.RandF32(tensor.Shape{n}, seed).Storage().F32() }
	q, comp, latent := data(rows*qdim, 7), data(rows*width, 9), data(rows*rank, 11)
	weights := profileBuffer(t, data(heads*nope*rank, 13))
	inv := profileBuffer(t, data(rope/2, 15))
	host := [2][]float32{data(8*32*width, 17), data(8*32*width, 19)}
	slabs := []gpudecode.Buffer{latentHalfCache(t, host[0]), latentHalfCache(t, host[1])}
	table := make([]float32, rows*stride)
	for i := range table {
		table[i] = math.Float32frombits(uint32((i%2)<<16 | i/2))
	}
	queries := profileBuffer(t, make([]float32, rows*heads*width))
	got := make([]float32, rows*heads*rank)
	out := profileBuffer(t, got)
	dev := metal.Backend{}
	var profile backend.RecorderProfile
	r, err := dev.NewDecodeProfilingRecorder(16, &profile)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	paged := r.(interface {
		PagedMLADecode(q, compressed, latent, weights, inv, queries, out, table gpudecode.Buffer, slabs []gpudecode.Buffer, states []uint32, stride int, posDiv, scale float32) (bool, error)
	})
	used, err := paged.PagedMLADecode(profileBuffer(t, q), profileBuffer(t, comp), profileBuffer(t, latent), weights, inv, queries, out, profileBuffer(t, table), slabs, states, stride, 1.25, scale)
	if err != nil || !used {
		t.Fatalf("paged path used=%t: %v", used, err)
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}
	if len(profile.Events) != 4 || profile.Events[0].Label != "mla.paged.prepare" {
		t.Fatalf("unexpected dispatches: %v", profile.Events)
	}
	if err := out.DownloadF32(got); err != nil {
		t.Fatal(err)
	}
	for i := range rows {
		slot, pos := int(states[2*i]), int(states[2*i+1])
		cache := make([]float32, (pos+1)*width)
		for key := range pos {
			page := math.Float32bits(table[slot*stride+key/32])
			offset := (int(page&65535)*32 + key%32) * width
			copy(cache[key*width:][:width], host[page>>16][offset:][:width])
		}
		kv := latentHalfCache(t, cache)
		rec, err := dev.NewDecodeRecorder()
		if err != nil {
			t.Fatal(err)
		}
		defer rec.Free()
		mla := rec.(interface {
			latentAttention
			PrepareMLALatents(q, compressed, latent, weights, inv, queries, cache gpudecode.Buffer, rows, heads, nope, rope, rank, pos int, posDiv float32) error
		})
		if err := mla.PrepareMLALatents(profileBuffer(t, q[i*qdim:]), profileBuffer(t, comp[i*width:]), profileBuffer(t, latent[i*rank:]), weights, inv, queries, kv, 1, heads, nope, rope, rank, pos, 1.25); err != nil {
			t.Fatal(err)
		}
		if err := mla.AttendMLALatents(queries, kv, out, 1, pos+1, heads, rank, rope, scale); err != nil {
			t.Fatal(err)
		}
		if err := rec.Finish(); err != nil {
			t.Fatal(err)
		}
		want := make([]float32, heads*rank)
		if err := out.DownloadF32(want); err != nil {
			t.Fatal(err)
		}
		for j, v := range want {
			if x := got[i*heads*rank+j]; !(math.Abs(float64(x-v)) <= 2e-5) {
				t.Fatalf("slot %d value %d: paged %g, contiguous %g", slot, j, x, v)
			}
		}
	}
}
