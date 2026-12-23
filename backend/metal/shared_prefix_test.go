//go:build darwin && cgo

package metal

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
)

// Rows of one batch share pages, have private tails of different lengths, or
// share nothing. Every row must match a scalar softmax over its own keys.
func TestPagedAttentionSharedPrefix(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" || !(Backend{}).PagedF16KVAvailable() || !RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro paged KV and recorder profiling")
	}
	const shared, short, stride = 81, 40, 100 // pages
	// This row ends inside the prefix. Its table still lists later pages, as
	// after a truncated sequence.
	const ends = -60
	all := func(n int) (rows []int) {
		for range n {
			rows = append(rows, shared)
		}
		return rows
	}
	mixed := []int{0, shared, shared, short, shared, 0, shared, shared, shared, short, shared, shared, shared, 0, shared,
		shared, shared, shared, shared, shared, shared}
	ending := append(all(15), ends)
	for _, tc := range []struct {
		dim, heads, kvHeads int
		rows                []int // number of leading pages from the common prefix
		window              int
		used                bool
	}{
		{128, 32, 8, all(16), 0, true},
		{128, 32, 8, all(8), 0, true},
		{128, 32, 8, ending, 0, true},
		{128, 32, 8, all(5), 0, true},
		{128, 32, 8, all(3), 0, false},
		{128, 32, 8, mixed, 0, true},
		{128, 32, 8, mixed, 4096, true},
		{128, 32, 8, mixed, 2700, false}, // one row has more keys than the window
		{128, 16, 8, mixed, 0, true},
		{128, 16, 8, all(8), 0, false},
		{128, 16, 16, all(16), 0, false},
		{256, 16, 4, mixed, 0, true},
		{256, 16, 2, all(8), 0, true},
		{256, 8, 2, all(33), 0, true},
	} {
		t.Run(fmt.Sprintf("%dx%d_kv%d_rows%d_window%d", tc.heads, tc.dim, tc.kvHeads, len(tc.rows), tc.window), func(t *testing.T) {
			rng := rand.New(rand.NewPCG(5, 6))
			width, kvWidth, rows := tc.heads*tc.dim, tc.kvHeads*tc.dim, len(tc.rows)
			// Pages of the pool hold different keys. The table addresses
			// them in two slabs, out of order.
			const pool = 160
			random := func(n int, scale float64) []float32 {
				out := make([]float32, n)
				for i := range out {
					out[i] = float32(math.Round(rng.NormFloat64()*64) / 64 * scale)
				}
				return out
			}
			keys, values := random((pool*32+rows)*kvWidth, 1), random((pool*32+rows)*kvWidth, 1)
			var slabs []gpudecode.Buffer
			for range 4 {
				buf, err := NewDeviceBufferF16Zeros((pool/2 + rows) * 32 * kvWidth)
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(buf.Release)
				slabs = append(slabs, buf)
			}
			address := func(page int) float32 {
				return math.Float32frombits(uint32(page%2)<<16 | uint32(page/2))
			}
			inv := stridedBuffer(t, make([]float32, tc.dim/2))
			r, err := NewRecorder()
			if err != nil {
				t.Fatal(err)
			}
			defer r.Free()
			fill, initial := make([]float32, pool), make([]uint32, 2*pool*32)
			for i := range fill {
				fill[i] = address(i)
			}
			for i := range pool * 32 {
				initial[2*i+1] = uint32(i)
			}
			tb := stridedBuffer(t, fill)
			// One call appends at most 2,048 rows.
			for first := 0; first < pool*32; first += 1024 {
				if err := (decodeRecorder{r}).RecordPagedKVF16(stridedBuffer(t, keys[first*kvWidth:][:1024*kvWidth]),
					stridedBuffer(t, values[first*kvWidth:][:1024*kvWidth]), inv, tb, slabs, initial[2*first:][:2*1024], tc.kvHeads,
					tc.dim, tc.dim, kvWidth, 0, 0, pool, 1, 1, false); err != nil {
					t.Fatal(err)
				}
			}
			if err := r.Finish(); err != nil {
				t.Fatal(err)
			}

			table, states := make([]float32, rows*stride), make([]uint32, 2*rows)
			pages := make([][]int, rows)
			prefix := rng.Perm(pool)
			for i, common := range tc.rows {
				full := shared + rng.IntN(stride-1-shared)
				if i == rows-1 {
					full = shared // the last row has only its own token
				}
				if common < 0 {
					full, common = -common, shared
				}
				for p := range full {
					page := prefix[p]
					if p >= common {
						page = rng.IntN(pool)
					}
					if p == common && page == prefix[p] {
						page = (page + 1) % pool
					}
					pages[i] = append(pages[i], page)
					table[i*stride+p] = address(page)
				}
				for p := full + 1; p < shared; p++ {
					table[i*stride+p] = address(prefix[p])
				}
				own := pool + 2*i // written by this step
				pages[i] = append(pages[i], own)
				table[i*stride+full] = address(own)
				states[2*i], states[2*i+1] = uint32(i), uint32(full*32)
			}
			q := random(rows*width, 0.5)
			out := stridedBuffer(t, make([]float32, len(q)))
			step, err := NewProfilingRecorder(20)
			if err != nil {
				t.Fatal(err)
			}
			defer step.Free()
			own := pool * 32 * kvWidth
			if err := (decodeRecorder{step}).RecordPagedAttentionF16KV(stridedBuffer(t, q), stridedBuffer(t, keys[own:]),
				stridedBuffer(t, values[own:]), inv, out, stridedBuffer(t, table), slabs, states, rows, tc.heads, tc.kvHeads,
				tc.dim, tc.dim, width, kvWidth, 0, 0, stride, tc.window, 1, .0625, 1, false, false); err != nil {
				t.Fatal(err)
			}
			if err := step.Finish(); err != nil {
				t.Fatal(err)
			}
			profile, err := step.Profile()
			if err != nil {
				t.Fatal(err)
			}
			if used := strings.Contains(fmt.Sprint(profile), "shared_prefix"); used != tc.used {
				t.Errorf("shared prefix used: %t", used)
			}
			got := make([]float32, len(q))
			if err := out.DownloadF32(got); err != nil {
				t.Fatal(err)
			}
			for i := range rows {
				last := int(states[2*i+1])
				first := 0
				if tc.window > 0 {
					first = max(0, last+1-tc.window)
				}
				for h := range tc.heads {
					query := q[i*width+h*tc.dim:][:tc.dim]
					var scores []float64
					var tokens []int
					peak := math.Inf(-1)
					for key := first; key <= last; key++ {
						token := pages[i][key/32]*32 + key%32
						if key == last {
							token = pool*32 + i
						}
						at := token*kvWidth + h/(tc.heads/tc.kvHeads)*tc.dim
						var score float64
						for c, v := range keys[at:][:tc.dim] {
							score += float64(query[c]) * float64(v)
						}
						scores, tokens = append(scores, score*.0625), append(tokens, at)
						peak = max(peak, score*.0625)
					}
					mass, sum := 0.0, make([]float64, 8)
					for j, at := range tokens {
						weight := math.Exp(scores[j] - peak)
						mass += weight
						for c := range sum {
							sum[c] += weight * float64(values[at+c*(tc.dim/8)+c%3])
						}
					}
					for c := range sum {
						want := sum[c] / mass
						if delta := math.Abs(float64(got[i*width+h*tc.dim+c*(tc.dim/8)+c%3]) - want); !(delta < 1e-5) {
							t.Fatalf("row %d, head %d, channel %d differs by %g", i, h, c, delta)
						}
					}
				}
			}
		})
	}
}

// BenchmarkPagedSharedPrefix compares rows whose tables start with the same
// pages with rows that differ in their first page and share all others, which
// moves the same bytes through the kernel for unrelated rows.
func BenchmarkPagedSharedPrefix(b *testing.B) {
	if !(Backend{}).PagedF16KVAvailable() {
		b.Skip("requires argument buffers")
	}
	const layers, tail = 6, 9 // tail pages include the one being written
	for _, c := range []struct{ dim, heads, kvHeads int }{{128, 32, 8}, {128, 16, 8}, {256, 16, 4}, {256, 16, 2}} {
		for _, prefix := range []int{64, 256} {
			width, kvWidth, stride := c.heads*c.dim, c.kvHeads*c.dim, prefix+tail
			var slabs [layers][]gpudecode.Buffer
			for l := range slabs {
				for range 2 {
					buf, err := NewDeviceBufferF16Zeros((prefix + 16*(tail+1)) * 32 * kvWidth)
					if err != nil {
						b.Fatal(err)
					}
					slabs[l] = append(slabs[l], buf)
				}
			}
			for _, rows := range []int{4, 8, 16} {
				for _, shared := range []bool{false, true} {
					b.Run(fmt.Sprintf("%dx%d_kv%d/prefix%d/rows%d/shared=%t", c.heads, c.dim, c.kvHeads, prefix*32, rows, shared), func(b *testing.B) {
						f32 := func(data []float32) *DeviceBuffer {
							buf, err := NewDeviceBufferF32(data)
							if err != nil {
								b.Fatal(err)
							}
							b.Cleanup(buf.Release)
							return buf
						}
						table, states := make([]float32, rows*stride), make([]uint32, 2*rows)
						for i := range rows {
							for p := range stride {
								page := p
								if p >= prefix || p == 0 && !shared {
									page = prefix + i*(tail+1) + p%(prefix-1)
								}
								table[i*stride+p] = math.Float32frombits(uint32(page))
							}
							states[2*i], states[2*i+1] = uint32(i), uint32(32*(stride-1))
						}
						q, out := f32(make([]float32, rows*width)), f32(make([]float32, rows*width))
						kv, inv, tbl := f32(make([]float32, rows*kvWidth)), f32(make([]float32, c.dim/2)), f32(table)
						for b.Loop() {
							r, err := NewRecorder()
							if err != nil {
								b.Fatal(err)
							}
							for l := range slabs {
								if err := (decodeRecorder{r}).RecordPagedAttentionF16KV(q, kv, kv, inv, out, tbl, slabs[l], states, rows,
									c.heads, c.kvHeads, c.dim, c.dim, width, kvWidth, 0, 0, stride, 0, 1, .0625, 1, false, false); err != nil {
									b.Fatal(err)
								}
							}
							if err := r.Finish(); err != nil {
								b.Fatal(err)
							}
							r.Free()
						}
						b.ReportMetric(float64(b.Elapsed().Microseconds())/float64(b.N*layers), "µs/layer")
					})
				}
			}
			for l := range slabs {
				slabs[l][0].Release()
				slabs[l][1].Release()
			}
		}
	}
}
