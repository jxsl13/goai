//go:build darwin && cgo

package metal

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
)

// BenchmarkQwen4SparseAttention times one attention layer of Qwen4 at 4,096
// positions: the choice of 512 blocks, and the attention over them.
func BenchmarkQwen4SparseAttention(b *testing.B) {
	if !(Backend{}).PagedF16KVAvailable() {
		b.Skip("needs Metal argument buffers tier 2")
	}
	const (
		length, page, stride = 4096, 32, 4096 / 32
		heads, kvHeads, dk   = 16, 2, 256
		block, budget        = 4, 512
		scoreFloats          = 4 << 20
		indexHeads, indexDim = 4, 128
	)
	buffer := func(n int, f func(i int) float32) *DeviceBuffer {
		data := make([]float32, n)
		for i := range data {
			data[i] = f(i)
		}
		out, err := NewDeviceBufferF32(data)
		if err != nil {
			b.Fatal(err)
		}
		b.Cleanup(out.Release)
		return out
	}
	half := func(n int) *DeviceBuffer {
		out, err := NewDeviceBufferF16Zeros(n)
		if err != nil {
			b.Fatal(err)
		}
		b.Cleanup(out.Release)
		return out
	}
	noise := func(i int) float32 { return float32(math.Sin(float64(i) * 12.9898)) }
	table := buffer(stride, func(i int) float32 { return math.Float32frombits(uint32(i)) })
	inv := buffer(32, func(i int) float32 { return float32(math.Pow(1e7, -float64(i)/32)) })
	gain := buffer(indexDim, func(int) float32 { return 1 })
	slabs := []gpudecode.Buffer{half(length * kvHeads * dk), half(length * kvHeads * dk)}
	ix := gpudecode.BlockIndex{Table: table, Slabs: []gpudecode.Buffer{half(length * indexDim)}, TableStride: stride,
		Dim: indexDim, Block: block, RotaryDim: 64, PosDiv: 1, Eps: 1e-6}
	keys := buffer(length*indexDim, noise)
	scores := buffer(scoreFloats, func(int) float32 { return 0 })
	run := func(b *testing.B, record func(decodeRecorder) error) {
		b.Helper()
		r, err := NewRecorder()
		if err != nil {
			b.Fatal(err)
		}
		defer r.Free()
		if err := record(decodeRecorder{r}); err != nil {
			b.Fatal(err)
		}
		if err := r.Finish(); err != nil {
			b.Fatal(err)
		}
	}
	all := make([]uint32, 0, 2*length)
	for pos := range length {
		all = append(all, 0, uint32(pos))
	}
	run(b, func(r decodeRecorder) error { return r.AppendBlockIndex(ix, keys, gain, inv, all) })
	for _, rows := range []int{1, 2, 4, 8, 512} {
		states := all[2*(length-rows):]
		queries, q := buffer(rows*indexHeads*indexDim, noise), buffer(rows*heads*dk, noise)
		selected, out := buffer(rows*budget, noise), buffer(rows*heads*dk, noise)
		choose := func(r decodeRecorder) error {
			return r.SelectBlocks(ix, queries, gain, inv, scores, selected, states, indexHeads, budget)
		}
		run(b, choose)
		b.Run(fmt.Sprintf("select/%d", rows), func(b *testing.B) {
			for b.Loop() {
				run(b, choose)
			}
		})
		b.Run(fmt.Sprintf("attend/%d", rows), func(b *testing.B) {
			for b.Loop() {
				run(b, func(r decodeRecorder) error {
					return r.PagedBlockAttention(q, inv, selected, scores, out, table, slabs, states, stride, gpudecode.BlockAttention{
						Rows: rows, Heads: heads, KVHeads: kvHeads, HeadDim: dk, RotaryDim: 64, Block: block, Budget: budget, PosDiv: 1, Scale: 1.0 / 16})
				})
			}
		})
	}
}
