package cpu

type mhaHeadPack struct {
	src, dst   []float32
	headStride int
	transpose  bool
}

// mhaPackHeadMatrices reads head columns from interleaved rows. Each task
// writes a cache-sized span of rows, or of columns in a transposed view.
func mhaPackHeadMatrices(rows, width, stride, heads int, packs ...mhaHeadPack) {
	const tileRows = 32
	tiles := (rows + tileRows - 1) / tileRows
	span := rows * width
	parallelWork(heads*tiles, len(packs)*tileRows*width, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			head, start := t/tiles, (t%tiles)*tileRows
			end := min(start+tileRows, rows)
			offset := head * width
			for _, pack := range packs {
				dst := pack.dst[head*pack.headStride:][:span]
				if pack.transpose {
					mhaTransposeHeadTile(dst, pack.src, start, end, rows, width, stride, offset)
					continue
				}
				for row := start; row < end; row++ {
					copy(dst[row*width:][:width], pack.src[row*stride+offset:][:width])
				}
			}
		}
	})
}

func mhaTransposeHeadTileScalar(dst, src []float32, start, end, rows, width, stride, offset int) {
	for d := range width {
		column := dst[d*rows+start : d*rows+end]
		index := start*stride + offset + d
		for i := range column {
			column[i] = src[index]
			index += stride
		}
	}
}
