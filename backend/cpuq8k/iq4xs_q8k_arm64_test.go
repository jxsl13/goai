//go:build cgo && (darwin || linux) && goai_iq4q8

package cpuq8k

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/tensor"
)

const iqMinRows = 2

// Independently round the activations and accumulate one channel at a time.
// The native dot products sum exact integers before applying the block scale.
func iqReference(row *tensor.Tensor, raw []byte, n, k int) (*tensor.Tensor, error) {
	table := [16]int{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}
	x := row.Storage().F32()[row.Offset():][:k]
	out := tensor.New(tensor.F32, tensor.Shape{1, n})
	dst := out.Storage().F32()
	for b := range k / 256 {
		group := x[b*256:][:256]
		var peak float32
		for _, v := range group {
			if math.Abs(float64(v)) > math.Abs(float64(peak)) {
				peak = v
			}
		}
		if peak == 0 {
			continue
		}
		multiplier := float32(-127) / peak
		var q [256]int
		for j, v := range group {
			q[j] = int(math.RoundToEven(float64(float32(v * multiplier))))
		}
		for i := range n {
			p := raw[(i*(k/256)+b)*136:][:136]
			scale := half.WidenF16(binary.LittleEndian.Uint16(p)) * (1 / multiplier)
			h := int(binary.LittleEndian.Uint16(p[2:]))
			dot := 0
			for j, v := range q {
				s := j / 32
				low := int(p[4+s/2]) >> (4 * (s % 2)) & 15
				sub := (low | ((h>>(2*s))&3)<<4) - 32
				code := p[8+16*s+j%16] >> (4 * ((j / 16) % 2)) & 15
				dot += v * sub * table[code]
			}
			dst[i] = float32(math.FMA(float64(scale), float64(dot), float64(dst[i])))
		}
	}
	return out, nil
}

func TestIQ4XSQuantizedRows(t *testing.T) {
	if _, ok := backend.Get(backend.CPUQ8K); !ok {
		t.Skip("requires CPUQ8K")
	}
	const n, k = 129, 512
	p := provider{}
	raw := iqWeights(n, k, 11)
	x := tensor.New(tensor.F32, tensor.Shape{32, k})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = float32(math.Sin(.014 * float64(i)))
	}
	clear(x.Storage().F32()[:256])
	copy(x.Storage().F32()[256:], []float32{127, -127, 0.5, -1.5, 2.5})
	for rows := 1; rows <= 32; rows++ {
		batch, err := x.Slice(0, 0, rows)
		if err != nil {
			t.Fatal(err)
		}
		y, err := iqBatch(batch, raw, n, k)
		if err != nil {
			t.Fatal(err)
		}
		for i := range rows {
			row, err := x.Slice(0, i, i+1)
			if err != nil {
				t.Fatal(err)
			}
			one, err := p.QMatMul(row, raw, uint32(gguf.IQ4_XS), n, k)
			if err != nil {
				t.Fatal(err)
			}
			for j, v := range one.Storage().F32() {
				if math.Float32bits(v) != math.Float32bits(y.Storage().F32()[i*n+j]) {
					t.Fatalf("rows %d row %d channel %d", rows, i, j)
				}
			}
		}
	}
}
