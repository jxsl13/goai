//go:build goexperiment.simd && bf16pack12

package cpu

import "encoding/binary"

const bf16PackedFeatures = 16
const bf16ExponentPrefix = 0x7800

//go:noescape
func checkpointBF16Pack12Tile(x *float32, packed *byte, dst *float32, blocks int)

func encodeCheckpointBF16Pack12(weights []uint16, k, n int) ([]byte, []int) {
	if !gemmHasAVX512 || k%bf16PackedFeatures != 0 {
		return nil, nil
	}
	const tile = checkpointBF16Columns
	const blockWords = bf16PackedFeatures * tile
	out := make([]byte, 0, len(weights)*13/8)
	offsets := make([]int, n/tile)
	for t := range offsets {
		offsets[t] = len(out)
		weightsTile := weights[t*k*tile:][:k*tile]
		for start := 0; start < len(weightsTile); start += blockWords {
			block := weightsTile[start:][:blockWords]
			prefix := block[0] & bf16ExponentPrefix
			match := true
			for _, w := range block[1:] {
				if w&bf16ExponentPrefix != prefix {
					match = false
					break
				}
			}
			if !match {
				out = binary.LittleEndian.AppendUint32(out, 1)
				for _, w := range block {
					out = binary.LittleEndian.AppendUint16(out, w)
				}
				continue
			}
			out = binary.LittleEndian.AppendUint32(out, uint32(prefix)<<16)
			for j := 0; j < len(block); j += 2 * tile {
				pair := block[j:][:2*tile]
				for _, w := range pair {
					out = append(out, byte(w))
				}
				for col := range tile {
					a := byte(pair[col]>>8)&7 | byte(pair[col]>>12)&8
					b := byte(pair[col+tile]>>8)&7 | byte(pair[col+tile]>>12)&8
					out = append(out, a|b<<4)
				}
			}
		}
	}
	return out, offsets
}

func (w *residentBF16Weight) matmulPackedSingle(input, dst []float32, lo, hi int) bool {
	if w.packed12Offsets == nil {
		return false
	}
	for t := lo; t < hi; t++ {
		checkpointBF16Pack12Tile(&input[0], &w.packed12[w.packed12Offsets[t]], &dst[t*checkpointBF16Columns], w.k/bf16PackedFeatures)
	}
	return true
}
