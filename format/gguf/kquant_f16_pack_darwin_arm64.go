//go:build cgo

package gguf

import (
	"encoding/binary"
	"math"

	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/tensor"
)

// The four headers occupy one 64-byte lookup table. A scale byte is
// placed in the top byte of each 32-bit lane for the integer conversion.
var q4KHalfHeaderIndexes = func() [25][16]byte {
	var indexes [25][16]byte
	for lane := range 4 {
		base := 16 * lane
		indexes[0][2*lane], indexes[0][2*lane+1] = byte(base), byte(base+1)
		indexes[0][8+2*lane], indexes[0][9+2*lane] = byte(base+2), byte(base+3)
	}
	for i := 1; i < len(indexes); i++ {
		for j := range indexes[i] {
			indexes[i][j] = 0xff
		}
	}
	start := 1
	for pair := range 4 {
		for j := range 4 {
			subblock := 2*pair + j/2
			isMin := j % 2
			for lane := range 4 {
				base := 16 * lane
				if subblock < 4 {
					indexes[start+j][4*lane+3] = byte(base + 4 + subblock + 4*isMin)
				} else {
					indexes[start+j][4*lane+3] = byte(base + 8 + subblock)
					indexes[start+4+j][4*lane+3] = byte(base + subblock + 4*isMin)
				}
			}
		}
		start += 4
		if pair >= 2 {
			start += 4
		}
	}
	return indexes
}()

//go:noescape
func packQ4KBlocksF16(dst *uint16, q0, q1, q2, q3 *byte, headers, indexes *byte, blocks int)

// Alternate columns from each half so AMX can store its separate even and odd
// Z registers directly to the lower and upper output columns.
func packQ4KPanelF16(panel []uint16, weight []byte, k, rowBytes, col int, banded bool) {
	// Complete all columns of a 64 KiB feature band before starting the next.
	// The stores from each column group then share a cache-sized destination.
	blocksPerBand := k / qkK
	if banded {
		blocksPerBand = 4
	}
	for block := 0; block < k/qkK; block += blocksPerBand {
		count := min(blocksPerBand, k/qkK-block)
		for column := 0; column < 16; column += 2 {
			start := (col+column)*rowBytes + block*q4kBlockSize
			packQ4KBlocksF16(&panel[block*qkK*32+2*column],
				&weight[start], &weight[start+16*rowBytes], &weight[start+rowBytes], &weight[start+17*rowBytes],
				&q4KHalfHeaderIndexes[0][0], &qKByteToF32Indexes[0], count)
		}
	}
}

//go:noescape
func packQ6KBlockF16(dst *uint16, q0, q1, q2, q3 *byte, coeff *float32, indexes *byte)

func packQ6KPanelF16(panel []uint16, weight []byte, k, rowBytes, col int, banded bool) {
	var coeff [16][4]float32
	var from [4]*byte
	// Keep the current feature block hot across all column groups.
	featuresPerBand := k
	if banded {
		featuresPerBand = qkK
	}
	for first := 0; first < k; first += featuresPerBand {
		end := min(first+featuresPerBand, k)
		for column := 0; column < 16; column += 2 {
			for feature := first; feature < end; feature += qkK {
				for r := range 4 {
					start := (col+column+r/2+16*(r%2))*rowBytes + (feature/qkK)*q6kBlockSize
					blk := weight[start:][:q6kBlockSize]
					from[r] = &blk[0]
					d := half.WidenF16(binary.LittleEndian.Uint16(blk[208:]))
					for h := range 16 {
						coeff[h][r] = d * float32(int8(blk[192+h]))
					}
				}
				packQ6KBlockF16(&panel[feature*32+2*column], from[0], from[1], from[2], from[3], &coeff[0][0], &qKByteToF32Indexes[0])
			}
		}
	}
}

func kquantF16Packer(qt QuantType, weight []byte, rows, k, rowBytes int) func([]uint16, int) {
	pack := packQ6KPanelF16
	if qt == Q4_K {
		pack = packQ4KPanelF16
	}
	// Physical M2 measurements favor feature bands for long prompts.
	const minBandedRows = 512
	banded := rows >= minBandedRows
	return func(panel []uint16, col int) {
		pack(panel, weight, k, rowBytes, col, banded)
	}
}

func quantDecodeAMXHalf(input []float32, weight []byte, output []float32, qt QuantType, m, n, k, rowBytes int) bool {
	projection := bf16amx.F16Projection{Output: output, Columns: n, Pack: kquantF16Packer(qt, weight, m, k, rowBytes)}
	return bf16amx.PackedF16Group(input, m, k, qmatmulParallelChunks, []bf16amx.F16Projection{projection})
}

func quantDecodeAMXHalfGroup(x *tensor.Tensor, weights []QuantTensor) ([3]*tensor.Tensor, bool) {
	var out [3]*tensor.Tensor
	var dst [3][]float32
	m, k := x.Shape()[0], x.Shape()[1]
	for _, w := range weights {
		if !eligibleAMXHalf(w, m, k) {
			return out, false
		}
	}
	for i, w := range weights {
		out[i] = tensor.New(tensor.F32, tensor.Shape{m, w.Shape[0]})
		dst[i] = out[i].Storage().F32()
	}
	if !quantDecodeAMXHalfGroupInto(dst[:len(weights)], x, weights) {
		return [3]*tensor.Tensor{}, false
	}
	return out, true
}

func eligibleAMXHalf(w QuantTensor, m, k int) bool {
	qt := QuantType(w.GGType)
	if len(w.Shape) != 2 || w.Shape[1] != k || (qt != Q4_K && qt != Q6_K) ||
		!bf16amx.EligibleF16(m, w.Shape[0], k) {
		return false
	}
	stride, err := byteSize(w.GGType, k)
	return err == nil && stride > 0 && m <= math.MaxInt/w.Shape[0] &&
		len(w.Data)/stride == w.Shape[0] && len(w.Data)%stride == 0
}

func quantDecodeAMXHalfGroupInto(dst [][]float32, x *tensor.Tensor, weights []QuantTensor) bool {
	var projections [3]bf16amx.F16Projection
	m, k := x.Shape()[0], x.Shape()[1]
	for i, w := range weights {
		if !eligibleAMXHalf(w, m, k) || len(dst[i]) != m*w.Shape[0] {
			return false
		}
		projections[i] = bf16amx.F16Projection{
			Output:  dst[i],
			Columns: w.Shape[0],
			Pack:    kquantF16Packer(QuantType(w.GGType), w.Data, m, k, len(w.Data)/w.Shape[0]),
		}
	}
	input := x.Storage().F32()[x.Offset():][:m*k]
	return bf16amx.PackedF16Group(input, m, k, qmatmulParallelChunks, projections[:len(weights)])
}
