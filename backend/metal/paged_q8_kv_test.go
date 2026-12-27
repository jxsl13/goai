//go:build darwin && cgo

package metal

import (
	"encoding/binary"
	"math"
	"slices"
	"strconv"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/internal/half"
)

// pagedQ8Fixture holds one slot whose pages live in reordered slabs: the
// first logical page is the second page of the extent slab, the second is
// the seed page, and later pages fill the extent slab in reverse.
type pagedQ8Fixture struct {
	t                      *testing.T
	dim, heads, kvHeads    int
	pages, tableStride     int
	table                  *DeviceBuffer
	pageIDs                []uint32
	f16Slabs, q8Slabs      []gpudecode.Buffer
	mixedSlabs             []gpudecode.Buffer // Q8 keys and four-bit values
	seedPages, extentPages int
}

func newPagedQ8Fixture(t *testing.T, dim, heads, kvHeads, tokens int) *pagedQ8Fixture {
	t.Helper()
	f := &pagedQ8Fixture{t: t, dim: dim, heads: heads, kvHeads: kvHeads, seedPages: 1}
	f.pages = (tokens + 31) / 32
	f.extentPages = f.pages
	f.tableStride = f.pages
	f.pageIDs = make([]uint32, f.pages)
	f.pageIDs[0] = 1<<16 | 1
	if f.pages > 1 {
		f.pageIDs[1] = 0
	}
	for i := 2; i < f.pages; i++ {
		f.pageIDs[i] = 1<<16 | uint32((f.pages-i+1)%f.extentPages)
	}
	if f.pages > 2 {
		f.pageIDs[f.pages-1] = 1 << 16
	}
	tableData := make([]float32, f.tableStride)
	for i, page := range f.pageIDs {
		tableData[i] = math.Float32frombits(page)
	}
	f.table = f.f32(tableData)
	kvDim := kvHeads * dim
	for _, pages := range []int{f.seedPages, f.extentPages} {
		for plane := range 2 {
			f.f16Slabs = append(f.f16Slabs, f.f16(pages*32*kvDim))
			q8, err := (Backend{}).NewDecodePagedQ8KVBuffer(pages * 32 * kvDim)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(q8.Release)
			f.q8Slabs = append(f.q8Slabs, q8)
			alloc := (Backend{}).NewDecodePagedQ8KVBuffer
			if plane == 1 {
				alloc = (Backend{}).NewDecodePagedQ4ValueBuffer
			}
			mixed, err := alloc(pages * 32 * kvDim)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(mixed.Release)
			f.mixedSlabs = append(f.mixedSlabs, mixed)
		}
	}
	return f
}

func (f *pagedQ8Fixture) f32(data []float32) *DeviceBuffer {
	f.t.Helper()
	buf, err := NewDeviceBufferF32(data)
	if err != nil {
		f.t.Fatal(err)
	}
	f.t.Cleanup(buf.Release)
	return buf
}

func (f *pagedQ8Fixture) f16(n int) *DeviceBuffer {
	f.t.Helper()
	buf, err := NewDeviceBufferF16Zeros(n)
	if err != nil {
		f.t.Fatal(err)
	}
	f.t.Cleanup(buf.Release)
	return buf
}

// q8Rows returns the dequantized K and V rows of the first n positions.
func (f *pagedQ8Fixture) q8Rows(n int) (keys, values []float32) {
	f.t.Helper()
	return f.byteRows(f.q8Slabs, n, false)
}

// mixedRows is q8Rows for the slabs with four-bit values.
func (f *pagedQ8Fixture) mixedRows(n int) (keys, values []float32) {
	f.t.Helper()
	return f.byteRows(f.mixedSlabs, n, true)
}

func (f *pagedQ8Fixture) byteRows(slabs []gpudecode.Buffer, n int, mixed bool) (keys, values []float32) {
	f.t.Helper()
	kvDim := f.kvHeads * f.dim
	pageBytes := pagedQ8KVPageBytes(kvDim)
	planes := make([][]byte, len(slabs))
	for i, slab := range slabs {
		b := slab.(*DeviceBuffer)
		planes[i] = make([]byte, b.ByteLen())
		if err := b.DownloadBytesRange(0, planes[i]); err != nil {
			f.t.Fatal(err)
		}
	}
	keys, values = make([]float32, n*kvDim), make([]float32, n*kvDim)
	for pos := range n {
		page := f.pageIDs[pos/32]
		slab, local := int(page>>16), int(page&0xffff)
		for plane, dst := range [][]float32{keys, values} {
			if mixed && plane == 1 {
				data := planes[2*slab+1][local*20*kvDim:]
				for col := range kvDim {
					at := (pos%32)*kvDim + col
					// Eight values per word: four low nibbles, then four high ones.
					code := data[at/8*4+at%4] >> (at & 4) & 15
					span := data[16*kvDim+at/32*4:]
					step, low := half.WidenF16(binary.LittleEndian.Uint16(span)), half.WidenF16(binary.LittleEndian.Uint16(span[2:]))
					dst[pos*kvDim+col] = float32(code)*step + low
				}
				continue
			}
			data := planes[2*slab+plane][local*pageBytes:]
			for col := range kvDim {
				at := (pos%32)*kvDim + col
				scale := half.WidenF16(binary.LittleEndian.Uint16(data[32*kvDim+at/32*2:]))
				dst[pos*kvDim+col] = float32(int8(data[at])) * scale
			}
		}
	}
	return keys, values
}

// f16Rows returns the binary16 K and V rows of the first n positions.
func (f *pagedQ8Fixture) f16Rows(n int) (keys, values []float32) {
	f.t.Helper()
	kvDim := f.kvHeads * f.dim
	planes := make([][]uint16, len(f.f16Slabs))
	for i, slab := range f.f16Slabs {
		b := slab.(*DeviceBuffer)
		planes[i] = make([]uint16, b.n)
		if err := b.downloadF16Bits(planes[i]); err != nil {
			f.t.Fatal(err)
		}
	}
	keys, values = make([]float32, n*kvDim), make([]float32, n*kvDim)
	for pos := range n {
		page := f.pageIDs[pos/32]
		row := (int(page&0xffff)*32 + pos%32) * kvDim
		for plane, dst := range [][]float32{keys, values} {
			src := planes[2*int(page>>16)+plane][row:]
			for col := range kvDim {
				dst[pos*kvDim+col] = half.WidenF16(src[col])
			}
		}
	}
	return keys, values
}

func pagedQ8Inputs(rows, width, salt int) []float32 {
	data := make([]float32, rows*width)
	for i := range data {
		data[i] = float32((i*salt)%257-128) / 96
	}
	return data
}

// A Q8 append rotates keys and queries exactly like the binary16 append
// and stores each key within half a quantization step of its binary16 copy.
func TestPagedQ8KVAppendMatchesF16(t *testing.T) {
	if !(Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	const dim, heads, kvHeads = 128, 4, 2
	const kvDim, qDim = kvHeads * dim, heads * dim
	const stride = qDim + 2*kvDim
	for _, tc := range []struct {
		name        string
		rotary      int
		interleaved bool
	}{
		{"full", dim, false}, {"interleaved", dim, true}, {"partial", dim / 2, false}, {"partialInterleaved", dim / 2, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := newPagedQ8Fixture(t, dim, heads, kvHeads, 96)
			states := []uint32{0, 30, 0, 31, 0, 32, 0, 65, 0, 95}
			rows := len(states) / 2
			packed := pagedQ8Inputs(rows, stride, 37)
			inv := make([]float32, dim/2)
			for i := range inv {
				inv[i] = float32(math.Pow(10000, -2*float64(i)/dim))
			}
			freq := f.f32(inv)
			run := func(storage pagedKVStorage) []float32 {
				t.Helper()
				input := f.f32(packed)
				out := f.f32(make([]float32, rows*qDim))
				rec, err := NewRecorder()
				if err != nil {
					t.Fatal(err)
				}
				defer rec.Free()
				record, slabs := decodeRecorder{rec}.RecordPagedAttentionF16KV, f.f16Slabs
				switch storage {
				case pagedQ8:
					record, slabs = decodeRecorder{rec}.RecordPagedAttentionQ8KV, f.q8Slabs
				case pagedQ8Q4:
					record, slabs = decodeRecorder{rec}.RecordPagedAttentionQ8Q4KV, f.mixedSlabs
				}
				if err := record(input, input, input, freq, out, f.table, slabs, states, len(states)/2, heads, kvHeads, dim, tc.rotary,
					stride, stride, qDim, qDim+kvDim, f.tableStride, 0, 3, .125, 1.0625, tc.interleaved, false); err != nil {
					t.Fatal(err)
				}
				if err := rec.Finish(); err != nil {
					t.Fatal(err)
				}
				rotated := make([]float32, rows*stride)
				if err := input.DownloadF32(rotated); err != nil {
					t.Fatal(err)
				}
				return rotated
			}
			wantQ, gotQ, mixedQ := run(pagedF16), run(pagedQ8), run(pagedQ8Q4)
			if !slices.Equal(wantQ, gotQ) || !slices.Equal(wantQ, mixedQ) {
				t.Fatal("Q8 append rotated queries differently")
			}
			wantK, wantV := f.f16Rows(96)
			gotK, gotV := f.q8Rows(96)
			mixedK, mixedV := f.mixedRows(96)
			if !slices.Equal(gotK, mixedK) {
				t.Fatal("four-bit values changed the stored keys")
			}
			for pos := range 96 {
				for first := pos * kvDim; first < (pos+1)*kvDim; first += 32 {
					want, got := wantV[first:first+32], mixedV[first:first+32]
					span := float64(slices.Max(want) - slices.Min(want))
					for i := range want {
						// Half of a fifteenth of the block's range plus binary16 rounding.
						if diff := math.Abs(float64(want[i] - got[i])); diff > span/30+3e-3 {
							t.Fatalf("row %d channel %d: four-bit value %g, binary16 %g", pos, first%kvDim+i, got[i], want[i])
						}
					}
				}
			}
			checked := 0
			for i := range rows {
				pos := int(states[2*i+1])
				for col := range kvDim {
					at := pos*kvDim + col
					for _, pair := range [][2]float32{{wantK[at], gotK[at]}, {wantV[at], gotV[at]}} {
						// Half a byte step of the largest value in a 32-channel block
						// (at most 3 here) plus binary16 rounding of the reference.
						if diff := math.Abs(float64(pair[0] - pair[1])); diff > 3.0/127/2+2e-3 {
							t.Fatalf("row %d channel %d: Q8 %g, binary16 %g", pos, col, pair[1], pair[0])
						}
						checked++
					}
				}
			}
			if checked != 2*rows*kvDim {
				t.Fatalf("checked %d values", checked)
			}
		})
	}
}

// Paged Q8 attention, tiled for a long prompt and compact for decode
// rows, matches attention computed in float64 from the stored bytes.
func TestPagedQ8AttentionMatchesStoredBytes(t *testing.T) {
	if !(Backend{}).PagedF16KVAvailable() || !RecorderProfilingAvailable() {
		t.Skip("requires Metal argument buffers and recorder profiling")
	}
	for _, dim := range []int{64, 96, 128, 256} {
		t.Run("dim"+strconv.Itoa(dim), func(t *testing.T) {
			checkPagedQ8Attention(t, dim, false)
		})
		t.Run("fourBitValues"+strconv.Itoa(dim), func(t *testing.T) {
			checkPagedQ8Attention(t, dim, true)
		})
	}
}

func checkPagedQ8Attention(t *testing.T, dim int, mixed bool) {
	const heads, kvHeads, prompt, decode = 4, 2, 200, 3
	kvDim, qDim := kvHeads*dim, heads*dim
	stride := qDim + 2*kvDim
	f := newPagedQ8Fixture(t, dim, heads, kvHeads, prompt+decode)
	inv := f.f32(make([]float32, dim/2))
	const scale = 0.09
	label := "mha.paged.q8"
	if mixed {
		label = "mha.paged.q8q4"
	}
	step := func(first, rows int, tiled bool) (queries, out []float32, flash int) {
		t.Helper()
		states := make([]uint32, 2*rows)
		for i := range rows {
			states[2*i+1] = uint32(first + i)
		}
		input := f.f32(pagedQ8Inputs(rows, stride, 31+first))
		result := f.f32(make([]float32, rows*qDim))
		rec, err := NewProfilingRecorder(8)
		if err != nil {
			t.Fatal(err)
		}
		defer rec.Free()
		record, slabs := decodeRecorder{rec}.RecordPagedAttentionQ8KV, f.q8Slabs
		if mixed {
			record, slabs = decodeRecorder{rec}.RecordPagedAttentionQ8Q4KV, f.mixedSlabs
		}
		if err := record(input, input, input, inv, result, f.table, slabs, states,
			rows, heads, kvHeads, dim, dim, stride, stride, qDim, qDim+kvDim, f.tableStride, 0, 1, scale, 1, false, tiled); err != nil {
			t.Fatal(err)
		}
		if err := rec.Finish(); err != nil {
			t.Fatal(err)
		}
		profile, err := rec.Profile()
		if err != nil {
			t.Fatal(err)
		}
		for _, event := range profile.Events {
			switch event.Label {
			case label + ".flash_mm":
				flash++
			case label + ".attention", label + ".rope_append":
			default:
				t.Fatalf("attention recorded %s, want %s kernels", event.Label, label)
			}
		}
		queries, out = make([]float32, rows*stride), make([]float32, rows*qDim)
		if err := input.DownloadF32(queries); err != nil {
			t.Fatal(err)
		}
		if err := result.DownloadF32(out); err != nil {
			t.Fatal(err)
		}
		return queries, out, flash
	}
	check := func(first int, queries, got []float32) {
		t.Helper()
		rows := len(got) / qDim
		read := f.q8Rows
		if mixed {
			read = f.mixedRows
		}
		keys, values := read(first + rows)
		for row := range rows {
			pos := first + row
			for h := range heads {
				kvHead := h / (heads / kvHeads)
				q := queries[row*stride+h*dim:]
				scores := make([]float64, pos+1)
				peak := math.Inf(-1)
				for j := range scores {
					var dot float64
					for d := range dim {
						dot += float64(q[d]) * float64(keys[j*kvDim+kvHead*dim+d])
					}
					scores[j] = dot * scale
					peak = max(peak, scores[j])
				}
				var mass float64
				for j := range scores {
					scores[j] = math.Exp(scores[j] - peak)
					mass += scores[j]
				}
				for d := range dim {
					var want float64
					for j, w := range scores {
						want += w * float64(values[j*kvDim+kvHead*dim+d])
					}
					want /= mass
					if value := got[row*qDim+h*dim+d]; math.Abs(float64(value)-want) > 2e-4 || math.IsNaN(float64(value)) {
						t.Fatalf("position %d head %d channel %d = %g, want %g", pos, h, d, value, want)
					}
				}
			}
		}
	}
	queries, out, flash := step(0, prompt, true)
	if dim != 64 && flash != 1 {
		t.Fatalf("prompt recorded %d tiled Q8 dispatches", flash)
	}
	check(0, queries, out)
	for i := range decode {
		queries, out, flash = step(prompt+i, 1, true)
		if flash != 0 {
			t.Fatal("one decode row used the tiled kernel")
		}
		check(prompt+i, queries, out)
	}
}

// A Q8 slab must hold whole 34-byte-per-channel pages; binary16 slabs are
// refused, and so are partial pages.
func TestPagedQ8KVRejectsBinary16Slabs(t *testing.T) {
	if !(Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	const dim = 64
	f := newPagedQ8Fixture(t, dim, 1, 1, 32)
	rec, err := NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()
	k := f.f32(make([]float32, dim))
	inv := f.f32(make([]float32, dim/2))
	d := decodeRecorder{rec}
	if err := d.RecordPagedKVQ8(k, k, inv, f.table, f.f16Slabs[:2], []uint32{0, 0}, 1, dim, dim, dim, 0, 0, f.tableStride, 1, 1, false); err == nil {
		t.Fatal("Q8 append accepted binary16 slabs")
	}
	if err := d.RecordPagedKVF16(k, k, inv, f.table, f.q8Slabs[:2], []uint32{0, 0}, 1, dim, dim, dim, 0, 0, f.tableStride, 1, 1, false); err == nil {
		t.Fatal("binary16 append accepted Q8 slabs")
	}
	// The value slab of a Q8 pair does not hold whole pages of four-bit values.
	if err := d.RecordPagedKVQ8Q4(k, k, inv, f.table, f.q8Slabs[:2], []uint32{0, 0}, 1, dim, dim, dim, 0, 0, f.tableStride, 1, 1, false); err == nil {
		t.Fatal("four-bit append accepted Q8 values")
	}
	for _, alloc := range []func(int) (gpudecode.Buffer, error){(Backend{}).NewDecodePagedQ8KVBuffer, (Backend{}).NewDecodePagedQ4ValueBuffer} {
		if _, err := alloc(32*dim + 32); err == nil {
			t.Fatal("allocated a partial Q8 page")
		}
	}
}

func TestPagedAttentionLeadingOutputs(t *testing.T) {
	if !(Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	const dim, heads, rows = 64, 2, 65
	const width = heads * dim
	states := make([]uint32, 2*rows)
	for i := range rows {
		states[2*i+1] = uint32(i)
	}
	for _, q8 := range []bool{false, true} {
		run := func(outputs int) ([]float32, []float32, []float32) {
			t.Helper()
			f := newPagedQ8Fixture(t, dim, heads, 1, rows)
			input := f.f32(pagedQ8Inputs(rows, width, 2))
			k := f.f32(pagedQ8Inputs(rows, dim, 5))
			v := f.f32(pagedQ8Inputs(rows, dim, 8))
			freq := f.f32(make([]float32, dim/2))
			const guard = -12345
			data := make([]float32, rows*width)
			for i := range data {
				data[i] = guard
			}
			out := f.f32(data)
			rec, err := NewRecorder()
			if err != nil {
				t.Fatal(err)
			}
			defer rec.Free()
			record, slabs := decodeRecorder{rec}.RecordPagedAttentionF16KV, f.f16Slabs
			read := f.f16Rows
			if q8 {
				record, slabs, read = decodeRecorder{rec}.RecordPagedAttentionQ8KV, f.q8Slabs, f.q8Rows
			}
			for _, n := range []int{-1, 0, rows + 1, outputs} {
				err = record(input, k, v, freq, out, f.table, slabs, states, n, heads, 1, dim, dim, width, dim, 0, 0, f.tableStride, 0, 1, .125, 1, false, false)
				if (err == nil) != (n == outputs) {
					t.Fatalf("Q8=%v output rows %d: %v", q8, n, err)
				}
			}
			if err := rec.Finish(); err != nil {
				t.Fatal(err)
			}
			if err := out.DownloadF32(data); err != nil {
				t.Fatal(err)
			}
			for _, x := range data[outputs*width:] {
				if x != guard {
					t.Fatal("attention wrote past selected rows")
				}
			}
			keys, values := read(rows)
			return data[:outputs*width], keys, values
		}
		all, wantK, wantV := run(rows)
		got, keys, values := run(3)
		if !slices.Equal(keys, wantK) || !slices.Equal(values, wantV) || !slices.Equal(got, all[:len(got)]) {
			t.Fatalf("Q8=%v: leading attention changed outputs or KV", q8)
		}
	}
}
