//go:build goexperiment.simd && bf16pack12

package cpu

import "encoding/binary"

//go:noescape
func checkpointBF16Unpack32(x *float32, packed *byte, dst *float32, features int)

func encodeCheckpointBF16Pack12(weights []uint16, k, n int) ([]byte, []int) {
	if !gemmHasAVX512 || n%32 != 0 {
		return nil, nil
	}
	out := make([]byte, len(weights)*2)
	offsets := make([]int, n/32)
	for pair := range offsets {
		first := weights[2*pair*k*16:][:k*16]
		second := weights[(2*pair+1)*k*16:][:k*16]
		offsets[pair] = pair * k * 64
		panel := out[offsets[pair]:][:k*64]
		for feature := range k {
			row := panel[feature*64:][:64]
			for column := range 16 {
				binary.LittleEndian.PutUint16(row[column*2:], first[feature*16+column])
				binary.LittleEndian.PutUint16(row[32+column*2:], second[feature*16+column])
			}
		}
	}
	return out, offsets
}

func (w *residentBF16Weight) matmulPackedSingle(input, dst []float32, lo, hi int) bool {
	if w.packed12Offsets == nil {
		return false
	}
	runTail := func(tile int) {
		checkpointBF16Tile1x16AVX512(&input[0], &w.packed[tile*w.k*16], &dst[tile*16], w.k, w.k, w.n)
	}
	if lo%2 != 0 && lo < hi {
		runTail(lo)
		lo++
	}
	for ; lo+2 <= hi; lo += 2 {
		checkpointBF16Unpack32(&input[0], &w.packed12[w.packed12Offsets[lo/2]], &dst[lo*16], w.k)
	}
	if lo < hi {
		runTail(lo)
	}
	return true
}
