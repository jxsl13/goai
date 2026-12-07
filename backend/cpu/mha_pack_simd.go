//go:build goexperiment.simd && (amd64 || arm64)

package cpu

import "simd/archsimd"

func mhaTransposeHeadTile(dst, src []float32, start, end, rows, width, stride, offset int) {
	// The x86 lane shuffles use AVX. Reuse the CPU backend's short
	// projection capability, which also requires FMA on x86.
	if !shortProjectionSIMD() {
		mhaTransposeHeadTileScalar(dst, src, start, end, rows, width, stride, offset)
		return
	}
	rowEnd := start + ((end - start) &^ 3)
	colEnd := width &^ 3
	for row := start; row < rowEnd; row += 4 {
		base := row*stride + offset
		r0 := src[base:][:width]
		r1 := src[base+stride:][:width]
		r2 := src[base+2*stride:][:width]
		r3 := src[base+3*stride:][:width]
		for d := 0; d < colEnd; d += 4 {
			a := checkpointBits(archsimd.LoadFloat32x4(r0[d:]))
			b := checkpointBits(archsimd.LoadFloat32x4(r1[d:]))
			c := checkpointBits(archsimd.LoadFloat32x4(r2[d:]))
			dv := checkpointBits(archsimd.LoadFloat32x4(r3[d:]))
			lo0, lo1 := a.InterleaveLo(c), b.InterleaveLo(dv)
			hi0, hi1 := a.InterleaveHi(c), b.InterleaveHi(dv)
			base := d*rows + row
			checkpointFloat(lo0.InterleaveLo(lo1)).Store(dst[base:])
			checkpointFloat(lo0.InterleaveHi(lo1)).Store(dst[base+rows:])
			checkpointFloat(hi0.InterleaveLo(hi1)).Store(dst[base+2*rows:])
			checkpointFloat(hi0.InterleaveHi(hi1)).Store(dst[base+3*rows:])
		}
	}
	mhaTransposeHeadTileScalar(dst[colEnd*rows:], src, start, rowEnd, rows, width-colEnd, stride, offset+colEnd)
	mhaTransposeHeadTileScalar(dst, src, rowEnd, end, rows, width, stride, offset)
}
