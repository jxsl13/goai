//go:build darwin && cgo

package metal

import (
	"cmp"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/internal/half"
)

type qwen4Test struct {
	*testing.T
	rng *rand.Rand
}

func newQwen4Test(t *testing.T) *qwen4Test {
	t.Helper()
	if !(Backend{}).PagedF16KVAvailable() {
		t.Skip("needs Metal argument buffers tier 2")
	}
	return &qwen4Test{t, rand.New(rand.NewPCG(4, 46))}
}

func (t *qwen4Test) random(n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(t.rng.NormFloat64())
	}
	return out
}

func (t *qwen4Test) buffer(data []float32) *DeviceBuffer {
	t.Helper()
	b, err := NewDeviceBufferF32(data)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(b.Release)
	return b
}

func (t *qwen4Test) read(b *DeviceBuffer) []float32 {
	t.Helper()
	out := make([]float32, b.n)
	if err := b.DownloadF32(out); err != nil {
		t.Fatal(err)
	}
	return out
}

func (t *qwen4Test) run(record func(decodeRecorder) error) {
	t.Helper()
	r, err := NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	if err := record(decodeRecorder{r}); err != nil {
		t.Fatal(err)
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}
}

func (t *qwen4Test) near(name string, got, want []float32) {
	t.Helper()
	for i := range want {
		if d := math.Abs(float64(got[i] - want[i])); !(d <= 2e-5*(1+math.Abs(float64(want[i])))) {
			t.Fatalf("%s[%d] = %g, want %g", name, i, got[i], want[i])
		}
	}
}

func normalized(x, gain []float32, eps float64) []float32 {
	var sum float64
	for _, v := range x {
		sum += float64(v) * float64(v)
	}
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = float32(float64(v) / math.Sqrt(sum/float64(len(x))+eps) * float64(gain[i]))
	}
	return out
}

func logistic(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

func TestQwen4StreamStep(t0 *testing.T) {
	t := newQwen4Test(t0)
	s := gpudecode.StreamShape{Rows: 3, Streams: 4, Dim: 160}
	const stride, offset, eps = 13, 5, 1e-6
	wide := s.Streams * s.Dim
	x, block, weights, gain := t.random(s.Rows*wide), t.random(s.Rows*s.Dim), t.random(s.Rows*stride), t.random(wide)
	for _, tc := range []struct{ add, norm bool }{{true, false}, {false, true}, {true, true}} {
		xb, nb := t.buffer(x), t.buffer(make([]float32, len(x)))
		var blockArg, normArg gpudecode.Buffer
		wantX, wantN := slices.Clone(x), make([]float32, len(x))
		if tc.add {
			blockArg = t.buffer(block)
			for i := range wantX {
				row, stream, ch := i/wide, i%wide/s.Dim, i%s.Dim
				wantX[i] += float32(2*logistic(float64(weights[row*stride+offset+stream])/4)) * block[row*s.Dim+ch]
			}
		}
		if tc.norm {
			normArg = nb
			for i := 0; i < len(x); i += s.Dim {
				copy(wantN[i:], normalized(wantX[i:i+s.Dim], gain[i%wide:][:s.Dim], eps))
			}
		}
		t.run(func(r decodeRecorder) error {
			return r.StreamStep(xb, blockArg, t.buffer(weights), t.buffer(gain), normArg, s, stride, offset, eps)
		})
		t.near("streams", t.read(xb), wantX)
		t.near("normalized", t.read(nb), wantN)
	}
}

func TestQwen4StreamMix(t0 *testing.T) {
	t := newQwen4Test(t0)
	const rank, stride = 9, 12
	down, low := t.random(2*stride), t.buffer(make([]float32, 2*rank))
	want := make([]float32, 2*rank)
	for i := range want {
		v := float64(down[i/rank*stride+i%rank]) / 4
		want[i] = float32(v * logistic(v))
	}
	s := gpudecode.StreamShape{Rows: 2, Streams: 4, Dim: 64}
	wide := s.Rows * s.Streams * s.Dim
	normed, gate := t.random(wide), t.random(wide)
	mixed, block := t.buffer(t.random(s.Rows*s.Dim)), t.buffer(t.random(s.Rows*s.Dim))
	t.run(func(r decodeRecorder) error {
		if err := r.StreamGateInput(t.buffer(down), low, 2, 4, rank, stride); err != nil {
			return err
		}
		return r.StreamMix(t.buffer(normed), t.buffer(gate), mixed, block, s)
	})
	t.near("gate input", t.read(low), want)
	want = make([]float32, s.Rows*s.Dim)
	for i := range normed {
		row, ch := i/(s.Streams*s.Dim), i%s.Dim
		want[row*s.Dim+ch] += float32(float64(normed[i]) * logistic(float64(gate[i])) / 4)
	}
	t.near("mixed", t.read(mixed), want)
	t.near("cleared block", t.read(block), make([]float32, len(want)))
}

func TestQwen4NGramGate(t0 *testing.T) {
	t := newQwen4Test(t0)
	const eps = 1e-6
	s := gpudecode.StreamShape{Rows: 3, Streams: 4, Dim: 64}
	wide := s.Streams * s.Dim
	x, key, value := t.random(s.Rows*wide), t.random(s.Rows*wide), t.random(s.Rows*s.Dim)
	clear(key[:s.Dim]) // a zero product has a gate of one half
	queryGain, keyGain, convGain := t.random(wide), t.random(wide), t.random(wide)
	gated, normed := t.buffer(make([]float32, len(x))), t.buffer(make([]float32, len(x)))
	t.run(func(r decodeRecorder) error {
		return r.NGramGate(t.buffer(x), t.buffer(key), t.buffer(value), t.buffer(queryGain), t.buffer(keyGain), t.buffer(convGain), gated, normed, s, eps)
	})
	var wantGated, wantNormed []float32
	for i := 0; i < len(x); i += s.Dim {
		g := i % wide
		q, k := normalized(x[i:i+s.Dim], queryGain[g:], eps), normalized(key[i:i+s.Dim], keyGain[g:], eps)
		var dot float64
		for j := range q {
			dot += float64(q[j]) * float64(k[j])
		}
		dot /= math.Sqrt(float64(s.Dim))
		gate := 0.5
		if dot != 0 {
			gate = logistic(math.Copysign(math.Sqrt(max(math.Abs(dot), 1e-6)), dot))
		}
		row := make([]float32, s.Dim)
		for j := range row {
			row[j] = float32(gate * float64(value[i/wide*s.Dim+j]))
		}
		wantGated = append(wantGated, row...)
		wantNormed = append(wantNormed, normalized(row, convGain[g:], eps)...)
	}
	t.near("gated", t.read(gated), wantGated)
	t.near("normed", t.read(normed), wantNormed)
}

func TestQwen4NGramConv(t0 *testing.T) {
	t := newQwen4Test(t0)
	const width, taps, dilation, keep = 16, 4, 3, 9
	// Slot 1 continues with a history, slot 0 starts anew.
	rows := []uint32{0, 1, 0, 1, 2, 1 << 31, 2, 1 << 31, 2, 1 << 31, 2, 1 << 31}
	n := len(rows) / 2
	x, gated, normed, filter, history := t.random(n*width), t.random(n*width), t.random(n*width), t.random(taps*width), t.random(2*keep*width)
	xb := t.buffer(x)
	t.run(func(r decodeRecorder) error {
		return r.NGramConv(xb, t.buffer(gated), t.buffer(normed), t.buffer(history), t.buffer(filter), rows, width, taps, dilation)
	})
	want := slices.Clone(x)
	for i := range want {
		row, ch := i/width, i%width
		first := int(rows[2*row])
		var sum float64
		for tap := range taps {
			from := row - (taps-1-tap)*dilation
			var v float32
			if from >= first {
				v = normed[from*width+ch]
			} else if rows[2*row+1]>>31 == 0 {
				v = history[(keep+keep+from-first)*width+ch]
			}
			sum += float64(filter[tap*width+ch]) * float64(v)
		}
		want[i] += gated[i] + float32(sum*logistic(sum))
	}
	t.near("streams", t.read(xb), want)
}

// pages maps the pages of two slots to three slabs out of order.
func (t *qwen4Test) pages(perSlot, row, parts int) (table *DeviceBuffer, slabs []gpudecode.Buffer, at func(slot, pos int) (slab, offset int)) {
	t.Helper()
	const slabPages = 3
	ids := make([]uint32, 2*perSlot)
	for i, p := range t.rng.Perm(len(ids)) {
		ids[i] = uint32(p/slabPages)<<16 | uint32(p%slabPages)
	}
	host := make([]float32, len(ids))
	for i, id := range ids {
		host[i] = math.Float32frombits(id)
	}
	for range (len(ids) + slabPages - 1) / slabPages * parts {
		b, err := NewDeviceBufferF16Zeros(slabPages * 32 * row)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(b.Release)
		slabs = append(slabs, b)
	}
	return t.buffer(host), slabs, func(slot, pos int) (int, int) {
		id := ids[slot*perSlot+pos/32]
		return int(id >> 16), (int(id&0xffff)*32 + pos%32) * row
	}
}

func rotated(x, inv []float32, pos int) []float32 {
	out := slices.Clone(x)
	for i, f := range inv {
		sin, cos := math.Sincos(float64(float32(pos) * f))
		a, b := float64(x[i]), float64(x[i+len(inv)])
		out[i], out[i+len(inv)] = float32(a*cos-b*sin), float32(a*sin+b*cos)
	}
	return out
}

func TestQwen4BlockSelection(t0 *testing.T) {
	t := newQwen4Test(t0)
	const dim, heads, block, budget, length, eps = 128, 4, 4, 9, 330, 1e-6
	inv := make([]float32, 16)
	for i := range inv {
		inv[i] = float32(math.Pow(1e4, -float64(i)/16))
	}
	table, slabs, at := t.pages((length+31)/32, dim, 1)
	kGain, qGain := t.random(dim), t.random(dim)
	ix := gpudecode.BlockIndex{Table: table, Slabs: slabs, TableStride: (length + 31) / 32, Dim: dim, Block: block, RotaryDim: 32, PosDiv: 1, Eps: eps}
	keys, queries := t.random(length*dim), t.random(length*heads*dim)
	// Two equal blocks tie. The earlier one must win if only one fits.
	copy(keys[80*dim:84*dim], keys[40*dim:44*dim])
	selected := t.buffer(make([]float32, length*budget))
	invBuf, kBuf, qBuf := t.buffer(inv), t.buffer(kGain), t.buffer(qGain)
	states := make([]uint32, 0, 2*length)
	for pos := range length {
		states = append(states, 1, uint32(pos))
	}
	// The cuts fall inside blocks. The score buffer holds a few rows at a time.
	scores := t.buffer(make([]float32, 5*length/block))
	for lo, i := 0, 0; lo < length; i++ {
		hi := min(length, lo+[]int{1, 2, 90, 5, 150}[i%5])
		k, q := t.buffer(keys[lo*dim:hi*dim]), t.buffer(queries[lo*heads*dim:hi*heads*dim])
		part := t.buffer(make([]float32, (hi-lo)*budget))
		t.run(func(r decodeRecorder) error {
			if err := r.AppendBlockIndex(ix, k, kBuf, invBuf, states[2*lo:2*hi]); err != nil {
				return err
			}
			if err := r.Barrier(); err != nil {
				return err
			}
			if err := r.SelectBlocks(ix, q, qBuf, invBuf, scores, part, states[2*lo:2*hi], heads, budget); err != nil {
				return err
			}
			return r.Blit(part, 0, selected, lo*budget, (hi-lo)*budget)
		})
		lo = hi
	}

	stored := make([][]float32, len(slabs))
	for i, s := range slabs {
		raw := make([]uint16, s.(*DeviceBuffer).n)
		if err := s.(*DeviceBuffer).downloadF16Bits(raw); err != nil {
			t.Fatal(err)
		}
		stored[i] = make([]float32, len(raw))
		for j, bits := range raw {
			stored[i][j] = half.WidenF16(bits)
		}
	}
	pooled := make([][]float32, length/block)
	for b := range pooled {
		mean := make([]float32, dim)
		for i := range block * dim {
			mean[i%dim] += keys[b*block*dim+i] / block
		}
		want := rotated(normalized(mean, kGain, eps), inv, b*block)
		slab, offset := at(1, b*block+block-1)
		pooled[b] = stored[slab][offset:][:dim]
		for i, v := range want {
			if math.Abs(float64(pooled[b][i]-v)) > 2e-3*(1+math.Abs(float64(v))) {
				t.Fatalf("block %d key[%d] = %g, want %g", b, i, pooled[b][i], v)
			}
		}
	}
	lists := t.read(selected)
	for pos := range length {
		visible := (pos + 1) / block
		order, score := make([]int, visible), make([]float64, visible)
		for head := range heads {
			q := rotated(normalized(queries[(pos*heads+head)*dim:][:dim], qGain, eps), inv, pos)
			for b := range visible {
				var dot float64
				for i, v := range pooled[b] {
					dot += float64(v) * float64(q[i])
				}
				score[b] += max(dot/math.Sqrt(dim), 0)
			}
		}
		for b := range order {
			order[b] = b
		}
		if visible > budget {
			slices.SortFunc(order, func(a, b int) int {
				if d := score[b] - score[a]; math.Abs(d) > 1e-5 {
					return cmp.Compare(d, 0)
				}
				return a - b
			})
			order = order[:budget]
			slices.Sort(order)
		}
		for i, b := range order {
			if got := math.Float32bits(lists[pos*budget+i]); int(got) != b {
				t.Fatalf("position %d selects block %d at %d, want %v", pos, got, i, order)
			}
		}
	}
}

func TestQwen4PagedBlockAttention(t0 *testing.T) {
	t := newQwen4Test(t0)
	// The kernel has variants for 256 channels and for groups of four heads.
	for _, shape := range [][2]int{{128, 4}, {256, 4}, {256, 16}, {128, 16}} {
		const kvHeads, block, budget, length = 2, 4, 6, 100
		dk, heads := shape[0], shape[1]
		row := kvHeads * dk
		inv := []float32{1, 0.3, 0.1, 0.03}
		stride := (length + 31) / 32
		table, slabs, _ := t.pages(stride, row, 2)
		k, v := t.random(length*row), t.random(length*row)
		var all, states []uint32
		for pos := range length {
			all = append(all, 0, uint32(pos))
		}
		positions := []int{2, 10, 23, 24, 99}
		lists := make([]float32, len(positions)*budget)
		visible := make([][]int, len(positions))
		for i, pos := range positions {
			states = append(states, 0, uint32(pos))
			blocks := t.rng.Perm((pos + 1) / block)
			blocks = blocks[:min(len(blocks), budget)]
			slices.Sort(blocks)
			for j, b := range blocks {
				lists[i*budget+j] = math.Float32frombits(uint32(b))
				for p := range block {
					visible[i] = append(visible[i], b*block+p)
				}
			}
			for p := (pos + 1) / block * block; p <= pos; p++ {
				visible[i] = append(visible[i], p)
			}
		}
		q, scale := t.random(len(positions)*heads*dk), float32(1/math.Sqrt(float64(dk)))
		out, invBuf := t.buffer(make([]float32, len(q))), t.buffer(inv)
		t.run(func(r decodeRecorder) error {
			if err := r.RecordPagedKVF16(t.buffer(k), t.buffer(v), invBuf, table, slabs, all, kvHeads, dk, 2*len(inv), row, 0, 0, stride, 1, 1, false); err != nil {
				return err
			}
			if err := r.Barrier(); err != nil {
				return err
			}
			shape := gpudecode.BlockAttention{Rows: len(positions), Heads: heads, KVHeads: kvHeads, HeadDim: dk,
				RotaryDim: 2 * len(inv), Block: block, Budget: budget, PosDiv: 1, Scale: scale}
			// The scores of two rows fit at a time.
			scores := t.buffer(make([]float32, 5*shape.ScoreFloats()/2))
			return r.PagedBlockAttention(t.buffer(q), invBuf, t.buffer(lists), scores, out, table, slabs, states, stride, shape)
		})
		got := t.read(out)
		for i, pos := range positions {
			for head := range heads {
				query := rotated(q[(i*heads+head)*dk:][:dk], inv, pos)
				from := head / (heads / kvHeads) * dk
				weights, sum := make([]float64, len(visible[i])), 0.0
				for j, p := range visible[i] {
					var dot float64
					for d, key := range rotated(k[p*row+from:][:dk], inv, p) {
						dot += float64(key) * float64(query[d])
					}
					weights[j] = math.Exp(dot * float64(scale))
					sum += weights[j]
				}
				for d := range dk {
					var want float64
					for j, p := range visible[i] {
						want += weights[j] / sum * float64(v[p*row+from+d])
					}
					if g := float64(got[(i*heads+head)*dk+d]); math.Abs(g-want) > 2e-3 {
						t.Fatalf("head width %d, position %d, head %d, channel %d: %g, want %g", dk, pos, head, d, g, want)
					}
				}
			}
		}
	}
}

func TestQwen4RejectsShortBuffers(t0 *testing.T) {
	t := newQwen4Test(t0)
	b := t.buffer(make([]float32, 64))
	r, err := NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	rec, s := decodeRecorder{r}, gpudecode.StreamShape{Rows: 1, Streams: 4, Dim: 32}
	ix := gpudecode.BlockIndex{Table: b, Slabs: []gpudecode.Buffer{b}, TableStride: 1, Dim: 64, Block: 4, PosDiv: 1}
	for name, err := range map[string]error{
		"stream step":  rec.StreamStep(b, nil, nil, b, b, s, 0, 0, 1e-6),
		"stream mix":   rec.StreamMix(b, b, b, b, s),
		"gate input":   rec.StreamGateInput(b, b, 2, 4, 40, 40),
		"n-gram gate":  rec.NGramGate(b, b, b, b, b, b, b, b, s, 1e-6),
		"n-gram conv":  rec.NGramConv(b, b, b, b, b, []uint32{0, 0}, 32, 4, 3),
		"slab type":    rec.AppendBlockIndex(ix, b, b, b, []uint32{0, 0}),
		"page table":   rec.AppendBlockIndex(ix, b, b, b, []uint32{0, 32}),
		"score buffer": rec.SelectBlocks(gpudecode.BlockIndex{Table: b, Slabs: ix.Slabs, TableStride: 64, Dim: 64, Block: 4, PosDiv: 1}, b, b, b, b, b, []uint32{0, 2000}, 4, 1),
	} {
		if err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}
