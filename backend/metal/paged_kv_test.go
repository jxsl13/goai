//go:build darwin && cgo

package metal

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
)

func TestPagedFlashAttentionReorderedSlabs(t *testing.T) {
	if !(Backend{}).PagedF16KVAvailable() || !RecorderProfilingAvailable() {
		t.Skip("requires Metal argument buffers and recorder profiling")
	}
	const dim, heads, kvHeads = 256, 4, 1
	const prefix, queries, tableStride = 257, 513, 32
	const context = prefix + queries
	const rows = queries + 2
	const qWidth = heads * dim
	pages := make([]uint32, (context+31)/32)
	pages[0] = 2 << 16
	pages[1] = 1<<16 | 2
	for i := 2; i < len(pages); i++ {
		pages[i] = uint32(len(pages) - i)
	}
	tableData := make([]float32, 3*tableStride)
	for i, page := range pages {
		tableData[tableStride+i] = math.Float32frombits(page)
	}
	tableData[2*tableStride] = math.Float32frombits(32)

	f32 := func(data []float32) *DeviceBuffer {
		t.Helper()
		buf, err := NewDeviceBufferF32(data)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(buf.Release)
		return buf
	}
	f16 := func(n int) *DeviceBuffer {
		t.Helper()
		buf, err := NewDeviceBufferF16Zeros(n)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(buf.Release)
		return buf
	}
	pack, err := NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer pack.Free()
	keys, values := make([]float32, context*dim), make([]float32, context*dim)
	for i := range keys {
		keys[i] = float32((i*17)%193-96) / 128
		values[i] = float32((i*47)%251-125) / 128
	}
	kb, vb := f32(keys), f32(values)
	denseK, denseV := f16(context*dim), f16(context*dim)
	slabs := []gpudecode.Buffer{
		f16(64 * 32 * dim), f16(64 * 32 * dim),
		f16(3 * 32 * dim), f16(3 * 32 * dim),
		f16(32 * dim), f16(32 * dim),
	}
	copyKV := func(first, count, offset int, k, v gpudecode.Buffer) {
		t.Helper()
		if err := (decodeRecorder{pack}).Copy2DF32ToF16Pair(kb, first*dim, dim, vb, first*dim, dim, k, offset, dim, v, offset, dim, count, dim); err != nil {
			t.Fatal(err)
		}
	}
	copyKV(0, context, 0, denseK, denseV)
	for i, page := range pages {
		slab, row := page>>16, int(page&0xffff)*32
		copyKV(i*32, min(32, context-i*32), row*dim, slabs[2*slab], slabs[2*slab+1])
	}
	if err := pack.Finish(); err != nil {
		t.Fatal(err)
	}

	queriesData := make([]float32, rows*qWidth)
	for i := range queriesData {
		queriesData[i] = float32((i*29)%263-131) / 128
	}
	states := make([]uint32, 2*rows)
	for i := range queries {
		states[2*(i+1)], states[2*(i+1)+1] = 1, uint32(prefix+i)
	}
	states[2*(rows-1)] = 2
	appendK, appendV := make([]float32, rows*dim), make([]float32, rows*dim)
	copy(appendK, keys[:dim])
	copy(appendV, values[:dim])
	copy(appendK[dim:], keys[prefix*dim:])
	copy(appendV[dim:], values[prefix*dim:])
	copy(appendK[(rows-1)*dim:], keys[dim:2*dim])
	copy(appendV[(rows-1)*dim:], values[dim:2*dim])
	q, k, v := f32(queriesData), f32(appendK), f32(appendV)
	inv, table := f32(make([]float32, dim/2)), f32(tableData)
	out := f32(make([]float32, rows*qWidth))
	const scale = 0.0625
	check := func(tiled bool) []float32 {
		t.Helper()
		r, err := NewProfilingRecorder(20)
		if err != nil {
			t.Fatal(err)
		}
		defer r.Free()
		if err := (decodeRecorder{r}).RecordPagedAttentionF16KV(q, k, v, inv, out, table, slabs, states,
			heads, kvHeads, dim, dim, qWidth, dim, 0, 0, tableStride, 0, 1, scale, 1, false, tiled); err != nil {
			t.Fatal(err)
		}
		if err := r.Finish(); err != nil {
			t.Fatal(err)
		}
		profile, err := r.Profile()
		if err != nil {
			t.Fatal(err)
		}
		var tiledCalls, compactCalls int
		for _, event := range profile.Events {
			switch event.Label {
			case "mha.paged.f16.flash_mm":
				tiledCalls++
			case "mha.paged.f16.attention":
				compactCalls++
			}
		}
		if tiled && (tiledCalls != 1 || compactCalls != 2) || !tiled && (tiledCalls != 0 || compactCalls != 1) {
			t.Fatalf("tiled=%v recorded %d tiled and %d compact dispatches", tiled, tiledCalls, compactCalls)
		}
		data := make([]float32, rows*qWidth)
		if err := out.DownloadF32(data); err != nil {
			t.Fatal(err)
		}
		return data
	}
	compact, tiled := check(false), check(true)
	denseQ := f32(queriesData[qWidth : (rows-1)*qWidth])
	denseOut := f32(make([]float32, queries*qWidth))
	r, err := NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	if err := r.MHAF16KVAt(denseQ, denseK, denseV, denseOut, 0, queries, context, qWidth, heads, kvHeads, dim, 1, 0, scale); err != nil {
		t.Fatal(err)
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}
	want := make([]float32, queries*qWidth)
	if err := denseOut.DownloadF32(want); err != nil {
		t.Fatal(err)
	}
	for i, value := range tiled[qWidth : (rows-1)*qWidth] {
		if math.Abs(float64(value-want[i])) > 2e-6 || math.IsNaN(float64(value)) {
			t.Fatalf("tiled value %d = %g, dense = %g", i, value, want[i])
		}
	}
	if !slices.Equal(tiled[:qWidth], compact[:qWidth]) || !slices.Equal(tiled[(rows-1)*qWidth:], compact[(rows-1)*qWidth:]) {
		t.Fatal("short rows changed in a mixed dispatch")
	}
	tableData[tableStride] = tableData[tableStride+1]
	if err := table.UploadF32(tableData); err != nil {
		t.Fatal(err)
	}
	mutated := check(true)
	if slices.Equal(tiled[qWidth:(rows-1)*qWidth], mutated[qWidth:(rows-1)*qWidth]) {
		t.Fatal("wrong physical page did not change tiled results")
	}
}
