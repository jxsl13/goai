//go:build darwin && cgo

package metal

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
)

func TestPagedFlashAttentionReorderedSlabs(t *testing.T) {
	if !(Backend{}).PagedF16KVAvailable() || !RecorderProfilingAvailable() {
		t.Skip("requires Metal argument buffers and recorder profiling")
	}
	m2Pro := DeviceName() == "Apple M2 Pro"
	for _, tc := range []struct {
		name                 string
		dim, prefix, queries int
		wantTiled, wantGroup bool
	}{
		{"wide", 256, 257, 513, true, false},
		{"short128", 128, 1024, 32, true, false},
		{"group128", 128, 2048, 16, m2Pro, m2Pro},
		{"below128", 128, 2047, 16, m2Pro, false},
		{"ragged128", 128, 1057, 33, true, m2Pro},
		{"above128", 128, 2048, 49, true, false},
		{"aligned128", 128, 1104, 48, true, m2Pro},
		{"ragged256", 256, 1024, 63, true, false},
		{"aligned256", 256, 1072, 16, m2Pro, false},
		{"short256", 256, 1537, 47, true, false},
		{"partial128", 128, 1024, 16, m2Pro, false},
		{"partial256", 256, 1537, 31, m2Pro, false},
		{"shortPrefix", 256, 1023, 31, false, false},
		{"shortSpan", 128, 1024, 15, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) { checkPagedFlashSlabs(t, tc.dim, tc.prefix, tc.queries, tc.wantTiled, tc.wantGroup) })
	}
}

func checkPagedFlashSlabs(t *testing.T, dim, prefix, queries int, wantTiled, wantGroup bool) {
	const heads, kvHeads, tableStride = 4, 1, 96
	context := prefix + queries
	rows := queries + 2
	qWidth := heads * dim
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
	tableData[2*tableStride] = math.Float32frombits(tableStride - 1)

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
		f16(tableStride * 32 * dim), f16(tableStride * 32 * dim),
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
			len(states)/2, heads, kvHeads, dim, dim, qWidth, dim, 0, 0, tableStride, 0, 1, scale, 1, false, tiled); err != nil {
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
		var grouped bool
		for _, event := range profile.Events {
			switch event.Label {
			case "mha.paged.f16.grouped_append":
				grouped = true
				tiledCalls++
			case "mha.paged.f16.flash_mm":
				tiledCalls++
			case "mha.paged.f16.attention":
				compactCalls++
			}
		}
		expectTile := tiled && wantTiled
		if grouped != (tiled && wantGroup) {
			t.Fatalf("grouped append = %v, want %v", grouped, tiled && wantGroup)
		}
		if expectTile && (tiledCalls != 1 || compactCalls != 2) || !expectTile && (tiledCalls != 0 || compactCalls != 1) {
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
	// Reach the last address in both the inline table and the larger
	// buffer-backed table. Redirect the first page to the same physical K/V.
	for _, count := range []int{64, 65} {
		for len(slabs) < 2*count {
			slabs = append(slabs, slabs[4], slabs[5])
		}
		tableData[tableStride] = math.Float32frombits(uint32(count-1) << 16)
		if err := table.UploadF32(tableData); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(check(false), compact) || !slices.Equal(check(true), tiled) {
			t.Fatalf("%d slab pairs changed attention", count)
		}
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

// Appending a packed projection must address the same keys and values
// as ordinary attention, including the first token of the next page.
func TestPagedKVAppendPackedProjection(t *testing.T) {
	if !(Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	const dim, heads = 64, 2
	const stride = (heads + 2) * dim
	const kOff, vOff = heads * dim, (heads + 1) * dim
	const rows, capacity = 3, 64 * dim
	states := []uint32{0, 30, 0, 31, 0, 32}
	packed := make([]float32, rows*stride)
	for i := range packed {
		packed[i] = float32(i%103-51) / 32
	}
	inv := make([]float32, dim/2)
	for i := range inv {
		inv[i] = float32(i+1) / 64
	}
	f32 := func(data []float32) *DeviceBuffer {
		t.Helper()
		buf, err := NewDeviceBufferF32(data)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(buf.Release)
		return buf
	}
	f16 := func() *DeviceBuffer {
		t.Helper()
		buf, err := NewDeviceBufferF16Zeros(capacity)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(buf.Release)
		return buf
	}
	table := f32([]float32{math.Float32frombits(1), 0})
	freq := f32(inv)
	run := func(only, interleaved bool) []uint16 {
		t.Helper()
		input := f32(packed)
		k, v := f16(), f16()
		slabs := []gpudecode.Buffer{k, v}
		rec, err := NewRecorder()
		if err != nil {
			t.Fatal(err)
		}
		defer rec.Free()
		d := decodeRecorder{rec}
		if only {
			err = d.RecordPagedKVF16(input, input, freq, table, slabs, states, 1, dim, dim, stride, kOff, vOff, 2, 2, 1.125, interleaved)
		} else {
			out := f32(make([]float32, rows*heads*dim))
			err = d.RecordPagedAttentionF16KV(input, input, input, freq, out, table, slabs, states, len(states)/2, heads, 1, dim, dim, stride, stride, kOff, vOff, 2, 0, 2, .125, 1.125, interleaved, false)
		}
		if err != nil {
			t.Fatal(err)
		}
		if err := rec.Finish(); err != nil {
			t.Fatal(err)
		}
		bits := make([]uint16, 2*capacity)
		if err := k.downloadF16Bits(bits[:capacity]); err != nil {
			t.Fatal(err)
		}
		if err := v.downloadF16Bits(bits[capacity:]); err != nil {
			t.Fatal(err)
		}
		return bits
	}
	for _, interleaved := range []bool{false, true} {
		if !slices.Equal(run(true, interleaved), run(false, interleaved)) {
			t.Fatalf("interleaved=%t: KV bits changed", interleaved)
		}
	}
}

func BenchmarkRecordPagedAttention(b *testing.B) {
	if !(Backend{}).PagedF16KVAvailable() {
		b.Skip("requires argument buffers")
	}
	const dim, heads = 128, 8
	alloc := func(n int, half bool) *DeviceBuffer {
		var buf *DeviceBuffer
		var err error
		if half {
			buf, err = NewDeviceBufferF16Zeros(n)
		} else {
			buf, err = NewDeviceBufferF32(make([]float32, n))
		}
		if err != nil {
			b.Fatal(err)
		}
		b.Cleanup(buf.Release)
		return buf
	}
	q, k, v := alloc(heads*dim, false), alloc(dim, false), alloc(dim, false)
	inv, out, table := alloc(dim/2, false), alloc(heads*dim, false), alloc(1, false)
	states := []uint32{0, 0}
	slabs := []gpudecode.Buffer{alloc(32*dim, true), alloc(32*dim, true)}
	r, err := NewRecorder()
	if err != nil {
		b.Fatal(err)
	}
	defer r.Free()
	record := func() {
		if err := (decodeRecorder{r}).RecordPagedAttentionF16KV(q, k, v, inv, out, table, slabs, states, len(states)/2, heads, 1, dim, dim, heads*dim, dim, 0, 0, 1, 0, 1, .125, 1, false, false); err != nil {
			b.Fatal(err)
		}
	}
	record()
	b.ReportAllocs()
	// Measure encoding only. Discard each command buffer after 32 layers.
	for b.Loop() {
		r.Free()
		if err := r.Reset(); err != nil {
			b.Fatal(err)
		}
		for range 32 {
			record()
		}
	}
}

// Compare different partition counts against a scalar softmax. Each slot
// repeats a shared, read-only page and appends to its own private page.
func TestPagedAttentionLongDecode(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" || !(Backend{}).PagedF16KVAvailable() {
		t.Skip("requires M2 Pro paged KV")
	}
	for _, c := range []struct{ dim, heads, kvHeads, window int }{
		{256, 16, 4, 0}, {256, 16, 2, 0}, {256, 8, 2, 0}, {256, 12, 4, 0}, {256, 16, 4, 1500},
		{128, 32, 8, 0}, {128, 12, 2, 0}, {128, 16, 16, 0}, {128, 32, 8, 1500},
	} {
		t.Run(fmt.Sprintf("%dx%d_kv%d_window%d", c.heads, c.dim, c.kvHeads, c.window), func(t *testing.T) {
			checkPagedLongDecode(t, c.dim, c.heads, c.kvHeads, c.window)
		})
	}
}

func checkPagedLongDecode(t *testing.T, dim, heads, kvHeads, window int) {
	t.Helper()
	width, kvWidth := heads*dim, kvHeads*dim
	const rows, stride = 16, 98
	half := func() *DeviceBuffer {
		t.Helper()
		buf, err := NewDeviceBufferF16Zeros((1 + rows) * 32 * kvWidth)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(buf.Release)
		return buf
	}
	slabs := []gpudecode.Buffer{half(), half()}
	table := make([]float32, rows*stride)
	states := make([]uint32, 2*rows)
	q := make([]float32, rows*width)
	for i := range rows {
		pages := stride - 1 - i
		table[i*stride+pages] = math.Float32frombits(uint32(i + 1))
		states[2*i], states[2*i+1] = uint32(i), uint32(pages*32)
		for h := range heads {
			// One channel in each half checks that lanes add up their scores.
			q[i*width+h*dim] = float32(h%16 + i - 13)
			q[i*width+h*dim+dim-3] = float32(h%5 - 2)
		}
	}
	k, v := make([]float32, (32+rows)*kvWidth), make([]float32, (32+rows)*kvWidth)
	for i := range 32 + rows {
		for h := range kvHeads {
			off := i*kvWidth + h*dim
			k[off] = float32((13*i+h)%31-15) / 8
			k[off+dim-3] = float32((5*i+h)%17-8) / 8
			for c := range dim {
				v[off+c] = float32(((7*i+3*h)%29-14)*(c%4+1)) / 64
			}
		}
	}
	inv := stridedBuffer(t, make([]float32, dim/2))
	tbl := stridedBuffer(t, table)
	initial := make([]uint32, 64)
	for i := range 32 {
		initial[2*i+1] = uint32(i)
	}
	r, err := NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	if err := (decodeRecorder{r}).RecordPagedKVF16(stridedBuffer(t, k[:32*kvWidth]), stridedBuffer(t, v[:32*kvWidth]),
		inv, tbl, slabs, initial, kvHeads, dim, dim, kvWidth, 0, 0, stride, 1, 1, false); err != nil {
		t.Fatal(err)
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}
	qb, kb, vb := stridedBuffer(t, q), stridedBuffer(t, k[32*kvWidth:]), stridedBuffer(t, v[32*kvWidth:])
	got := make([]float32, len(q))
	out := stridedBuffer(t, got)
	for count := 1; count <= rows; count++ {
		step, err := NewRecorder()
		if err != nil {
			t.Fatal(err)
		}
		err = (decodeRecorder{step}).RecordPagedAttentionF16KV(qb, kb, vb, inv, out, tbl, slabs, states[:2*count],
			count, heads, kvHeads, dim, dim, width, kvWidth, 0, 0, stride, window, 1, .0625, 1, false, false)
		if err == nil {
			err = step.Finish()
		}
		step.Free()
		if err != nil {
			t.Fatal(err)
		}
		if err := out.DownloadF32(got); err != nil {
			t.Fatal(err)
		}
		for i := range count {
			for h := range heads {
				kv := h / (heads / kvHeads)
				var sum, mass float64
				position := int(states[2*i+1])
				first := 0
				if window > 0 {
					first = max(0, position+1-window)
				}
				for key := first; key <= position; key++ {
					token := key % 32
					if key == position {
						token = 32 + i
					}
					off := token*kvWidth + kv*dim
					at := i*width + h*dim
					score := float64(q[at]*k[off]) + float64(q[at+dim-3]*k[off+dim-3])
					weight := math.Exp(score / 16)
					mass += weight
					sum += weight * float64(v[off])
				}
				for c := range dim {
					want := sum / mass * float64(c%4+1)
					if delta := math.Abs(float64(got[i*width+h*dim+c]) - want); !(delta <= 2e-6) {
						t.Fatalf("%d rows: slot %d head %d channel %d error %g", count, i, h, c, delta)
					}
				}
			}
		}
	}
}

// BenchmarkPagedPromptAppend times consecutive rows of a single sequence.
// Include the compact path and the full-tile crossover on either side.
func BenchmarkPagedPromptAppend(b *testing.B) {
	if !(Backend{}).PagedF16KVAvailable() {
		b.Skip("requires argument buffers")
	}
	const layers, capacity, width, kvWidth = 4, 8192, 4096, 1024
	const stride = capacity / 32
	for _, dim := range []int{128, 256} {
		var slabs []gpudecode.Buffer
		for range 2 {
			buf, err := NewDeviceBufferF16Zeros(capacity * kvWidth)
			if err != nil {
				b.Fatal(err)
			}
			b.Cleanup(buf.Release)
			slabs = append(slabs, buf)
		}
		f32 := func(data []float32) *DeviceBuffer {
			buf, err := NewDeviceBufferF32(data)
			if err != nil {
				b.Fatal(err)
			}
			b.Cleanup(buf.Release)
			return buf
		}
		pages := make([]float32, stride)
		for i := range pages {
			pages[i] = math.Float32frombits(uint32(i))
		}
		table, inv := f32(pages), f32(make([]float32, dim/2))
		q, out := f32(make([]float32, 64*width)), f32(make([]float32, 64*width))
		k, v := f32(make([]float32, 64*kvWidth)), f32(make([]float32, 64*kvWidth))
		for _, prefix := range []int{1024, 2048, 7936} {
			for _, rows := range []int{15, 16, 17, 24, 32, 33, 40, 48, 49, 63, 64} {
				b.Run(fmt.Sprintf("dim%d/prefix%d/rows%d", dim, prefix, rows), func(b *testing.B) {
					states := make([]uint32, 2*rows)
					for i := range rows {
						states[2*i+1] = uint32(prefix + i)
					}
					for b.Loop() {
						r, err := NewRecorder()
						if err != nil {
							b.Fatal(err)
						}
						for range layers {
							if err := (decodeRecorder{r}).RecordPagedAttentionF16KV(q, k, v, inv, out, table, slabs, states, rows,
								width/dim, kvWidth/dim, dim, dim, width, kvWidth, 0, 0, stride, 0, 1, .0625, 1, false, true); err != nil {
								r.Free()
								b.Fatal(err)
							}
						}
						err = r.Finish()
						r.Free()
						if err != nil {
							b.Fatal(err)
						}
					}
					b.ReportMetric(float64(b.Elapsed().Microseconds())/float64(b.N*layers), "µs/layer")
				})
			}
		}
	}
}
