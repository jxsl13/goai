//go:build darwin && cgo

package metal_test

import (
	"bytes"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/internal/bench"
	"github.com/jxsl13/goai/tensor"
)

type pagedLatentAttention interface {
	PagedMLADecode(q, compressed, latent, weights, inv, queries, out, table gpudecode.Buffer, slabs []gpudecode.Buffer, states []uint32, stride int, posDiv, scale float32) (bool, error)
}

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
	paged := r.(pagedLatentAttention)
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

// Eight queries exceed the score cap at this depth. The last queries cross
// a 32-token page boundary and the two pages reside in different slabs.
func TestPagedMLAConsecutiveAppend(t *testing.T) {
	requireMetalProfile(t)
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro")
	}
	const heads, rank, rope, nope = 16, 512, 64, 128
	const rows, pos = 8, 32765
	const width, qdim = rank + rope, heads * (nope + rope)
	const stride = (pos + rows + 31) / 32
	host := bench.RandF32(tensor.Shape{stride * 32, width}, 21).Storage().F32()
	contiguous := latentHalfCache(t, host)
	table := make([]float32, stride)
	var slabs [2]gpudecode.Buffer
	for i := range slabs {
		bank := make([]float32, ((stride+1)/2)*32*width)
		for page := i; page < stride; page += 2 {
			copy(bank[(page/2)*32*width:], host[page*32*width:(page+1)*32*width])
			table[page] = math.Float32frombits(uint32(i<<16 | page/2))
		}
		slabs[i] = latentHalfCache(t, bank)
	}
	states := make([]uint32, 2*rows)
	for i := range rows {
		states[2*i+1] = pos + uint32(i)
	}
	buf := func(n int, seed uint64) gpudecode.Buffer {
		return profileBuffer(t, bench.RandF32(tensor.Shape{n}, seed).Storage().F32())
	}
	q, comp, latent := buf(rows*qdim, 7), buf(rows*width, 9), buf(rows*rank, 11)
	weights, inv := buf(heads*nope*rank, 13), buf(rope/2, 15)
	result := make([]float32, rows*heads*rank+1)
	result[len(result)-1] = -12345
	queries := profileBuffer(t, make([]float32, rows*heads*width))
	out := profileBuffer(t, result)
	r, err := (metal.Backend{}).NewDecodeRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	mla := r.(interface {
		latentAttention
		PrepareMLALatents(q, compressed, latent, weights, inv, queries, cache gpudecode.Buffer, rows, heads, nope, rope, rank, pos int, posDiv float32) error
	})
	if err := mla.PrepareMLALatents(q, comp, latent, weights, inv, queries, contiguous, rows, heads, nope, rope, rank, pos, 1.25); err != nil {
		t.Fatal(err)
	}
	if err := mla.AttendMLALatents(queries, contiguous, out, rows, pos+rows, heads, rank, rope, 1.0/24); err != nil {
		t.Fatal(err)
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}
	want := make([]float32, len(result))
	if err := out.DownloadF32(want); err != nil {
		t.Fatal(err)
	}
	if want[len(want)-1] != -12345 {
		t.Fatal("contiguous output overwrote guard")
	}
	for i := range result[:len(result)-1] {
		result[i] = float32(math.NaN())
	}
	if err := out.UploadF32(result); err != nil {
		t.Fatal(err)
	}
	var trace backend.RecorderProfile
	r2, err := (metal.Backend{}).NewDecodeProfilingRecorder(16, &trace)
	if err != nil {
		t.Fatal(err)
	}
	defer r2.Free()
	used, err := r2.(pagedLatentAttention).PagedMLADecode(q, comp, latent, weights, inv, queries, out, profileBuffer(t, table), slabs[:], states, stride, 1.25, 1.0/24)
	if err != nil || !used {
		t.Fatalf("paged append used=%t: %v", used, err)
	}
	if err = r2.Finish(); err != nil {
		t.Fatal(err)
	}
	if len(trace.Events) != 7 || trace.Events[0].Label != "mla.paged.prepare" {
		t.Fatalf("expected one cache update and two score slices: %+v", trace)
	}
	if err := out.DownloadF32(result); err != nil {
		t.Fatal(err)
	}
	for i, v := range result {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || math.Float32bits(v) != math.Float32bits(want[i]) {
			t.Fatalf("output %d: %g, want %g", i, v, want[i])
		}
	}
	// Independent slots have different causal ranges. An oversized
	// mixed batch must decline before encoding the cache update.
	r3, err := (metal.Backend{}).NewDecodeRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer r3.Free()
	states[2*(rows-1)] = 1
	used, err = r3.(pagedLatentAttention).PagedMLADecode(q, comp, latent, weights, inv, queries, out,
		profileBuffer(t, append(table, table...)), slabs[:], states, stride, 1.25, 1.0/24)
	if err != nil || used {
		t.Fatalf("oversized mixed batch used=%t: %v", used, err)
	}
	for row := pos - 1; row <= pos+rows; row++ {
		page := row / 32
		a, b := make([]byte, width*2), make([]byte, width*2)
		if err := contiguous.DownloadBytesRange(row*width*2, a); err != nil {
			t.Fatal(err)
		}
		if err := slabs[page%2].(*metal.DeviceBuffer).DownloadBytesRange((page/2*32+row%32)*width*2, b); err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(a, b) {
			t.Fatalf("cache row %d differs", row)
		}
	}
}
