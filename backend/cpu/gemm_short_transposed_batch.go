//go:build goexperiment.simd && (amd64 || arm64) && !(darwin && arm64 && cgo)

package cpu

import "simd/archsimd"

const checkpointPanelColumns = 16

func packCheckpointPanelF32(dst, weights []float32, k, stride int) {
	const columns = checkpointPanelColumns
	for col := 0; col < columns; col += 4 {
		w0, w1 := weights[col*stride:][:k], weights[(col+1)*stride:][:k]
		w2, w3 := weights[(col+2)*stride:][:k], weights[(col+3)*stride:][:k]
		for p := 0; p < k; p += 4 {
			a, b := checkpointBits(archsimd.LoadFloat32x4(w0[p:])), checkpointBits(archsimd.LoadFloat32x4(w1[p:]))
			c, d := checkpointBits(archsimd.LoadFloat32x4(w2[p:])), checkpointBits(archsimd.LoadFloat32x4(w3[p:]))
			lo0, lo1 := a.InterleaveLo(c), b.InterleaveLo(d)
			hi0, hi1 := a.InterleaveHi(c), b.InterleaveHi(d)
			tile := dst[p*columns+col:]
			checkpointFloat(lo0.InterleaveLo(lo1)).Store(tile)
			checkpointFloat(lo0.InterleaveHi(lo1)).Store(tile[columns:])
			checkpointFloat(hi0.InterleaveLo(hi1)).Store(tile[2*columns:])
			checkpointFloat(hi0.InterleaveHi(hi1)).Store(tile[3*columns:])
		}
	}
}
