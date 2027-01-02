//go:build !purego

package realfft

import "github.com/jxsl13/goai/internal/parallel"

// Process both axes on the same worker. Pairing real rows lets short
// transforms use the same complex kernels on both axes.
func patch32(g Geometry, input, output []float32, par bool) bool {
	h, w := g.Height, g.Width
	if h%4 != 0 || w%4 != 0 || h*w > 16384 || g.Planes < 4 || g.Planes*h*w < 4096 {
		return false
	}
	rows, cols := axis32(w), axis32(h)
	if rows == nil || cols == nil {
		return false
	}
	n := g.Input.Numel()
	// The packed inverse can end in eight extra scalars. Overlap the
	// last vector block rather than reading beyond the logical input.
	if !imageSafe32(&input[0], n&^15) || n%16 != 0 && !imageSafe32(&input[n-16], 16) {
		return false
	}
	scale := float32(g.Scale())
	realSize, packed := h*w, h*(w+2)
	work := func(lo, hi int) {
		buf := imageBuffer32(packed + max(10*h, 4*w))
		defer imageScratch32.Put(buf)
		temp := (*buf)[:packed]
		scratch := (*buf)[packed:cap(*buf)]
		for i := lo; i < hi; i++ {
			if g.Inverse {
				cols.patchColumns(input[i*packed:], temp, w+2, 1, true, scratch)
				rows.patchRows(temp, output[i*realSize:], h, scale, true, scratch)
			} else {
				rows.patchRows(input[i*realSize:], temp, h, 1, false, scratch)
				cols.patchColumns(temp, output[i*packed:], w+2, scale, false, scratch)
			}
		}
	}
	if par {
		parallel.Rows(g.Planes, work)
	} else {
		work(0, g.Planes)
	}
	return true
}

func (p *imageAxis32) patchColumns(src, dst []float32, stride int, scale float32, inverse bool, scratch []float32) {
	h := p.n
	var block [4][]float32
	for j := range block {
		block[j] = scratch[j*2*h:][:2*h]
	}
	spare := scratch[8*h : 10*h]
	var sign uint64
	if inverse {
		sign = 1 << 63
	}
	// The source and destination are disjoint. The last group may
	// repeat columns from the preceding group to fill all four lanes.
	for i := 0; i < stride; i += 8 {
		off := min(i, stride-8)
		for j := 0; j < 4; j += 2 {
			imageStart32(&block[j][0], &block[j+1][0], &src[off+2*j], h*stride, 4*stride, 32, h/4, sign)
		}
		for j := range block {
			block[j], spare = p.finish(block[j], spare)
		}
		imageColumns32(&dst[off], &block, stride, h, scale)
	}
}

func (p *imageAxis32) patchRows(src, dst []float32, h int, scale float32, inverse bool, scratch []float32) {
	w := p.n
	a, b := scratch[:2*w], scratch[2*w:4*w]
	for y := 0; y < h; y += 2 {
		if inverse {
			x, z := src[y*(w+2):][:w+2], src[(y+1)*(w+2):][:w+2]
			patchJoin(&a[0], &x[0], w)
			a[0], a[1], a[w], a[w+1] = x[0], z[0], x[w], z[w]
			v := p.row(a, b, a)
			patchStore(&dst[y*w], &v[0], w, scale)
		} else {
			patchPack(&a[0], &src[y*w], w)
			v := p.row(a, b, a)
			patchSplit(&dst[y*(w+2)], &v[0], w)
			x, z := dst[y*(w+2):][:w+2], dst[(y+1)*(w+2):][:w+2]
			x[0], x[1], z[0], z[1] = v[0], 0, v[1], 0
			x[w], x[w+1], z[w], z[w+1] = v[w], 0, v[w+1], 0
		}
	}
}

//go:noescape
func patchPack(dst, src *float32, width int)

//go:noescape
func patchStore(dst, src *float32, width int, scale float32)

//go:noescape
func patchSplit(dst, src *float32, width int)

//go:noescape
func patchJoin(dst, src *float32, width int)
