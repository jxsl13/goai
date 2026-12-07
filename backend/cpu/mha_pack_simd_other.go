//go:build !(goexperiment.simd && (amd64 || arm64))

package cpu

func mhaTransposeHeadTile(dst, src []float32, start, end, rows, width, stride, offset int) {
	mhaTransposeHeadTileScalar(dst, src, start, end, rows, width, stride, offset)
}
