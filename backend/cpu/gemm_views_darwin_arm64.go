//go:build !cgo && goexperiment.simd

package cpu

import (
	"simd/archsimd"

	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/internal/hostmatmul"
	"github.com/jxsl13/goai/tensor"
)

// A matrix gradient usually presents one operand as a transpose.
// Pack from its original storage in the same order used by TileF32,
// without first creating a dense copy of the transposed tensor.
func matmulViewsF32(a, b, out *tensor.Tensor, m, k, n int) bool {
	const tile = 32
	if !bf16amx.Available() || m < tile || n < tile || m%tile != 0 || n%tile != 0 || k < 32 || k%4 != 0 || m > 2048 || k > 4096 || n > 4096 || m*k > 4<<20 {
		return false
	}
	lda, ta, oka := hostmatmul.BLASLayout(a)
	ldb, tb, okb := hostmatmul.BLASLayout(b)
	// Full packing scales better for tall dense products and wide
	// outputs with a short reduction. Keep double transposes on the
	// established path. Neither operand needs a copy for a full tile.
	if !oka || !okb || ta && tb || !ta && !tb && m > 256 || !tb && n > 2048 {
		return false
	}
	x := a.Storage().F32()[a.Offset():]
	w := b.Storage().F32()[b.Offset():]
	dst := out.Storage().F32()[:m*n]
	left := getF32Raw(m*k + 64)
	defer putF32(left)
	packed := alignedF32(*left, m*k)
	parallelWork(m/tile, tile*k, func(lo, hi int) {
		for row := lo * tile; row < hi*tile; row += tile {
			packTrainingPanel(packed[row*k:][:tile*k], x, row, k, lda, ta)
		}
	})
	parallelWork(n/tile, tile*m*k, func(lo, hi int) {
		right := getF32Raw(k*tile + 64)
		defer putF32(right)
		panel := alignedF32(*right, k*tile)
		for col := lo * tile; col < hi*tile; col += tile {
			packTrainingPanel(panel, w, col, k, ldb, !tb)
			for row := 0; row < m; row += tile {
				bf16amx.TileF32(&packed[row*k], &panel[0], &dst[row*n+col], k, n)
			}
		}
	})
	return true
}

func packTrainingPanel(dst, src []float32, start, k, stride int, featureMajor bool) {
	if !featureMajor {
		bf16amx.PackF32Panel(dst, src[start*stride:], k, stride, 32)
		return
	}
	for p := range k {
		x, y := src[start+p*stride:][:32], dst[p*32:][:32]
		for i := 0; i < 32; i += 16 {
			a, b := archsimd.LoadFloat32x4(x[i:]), archsimd.LoadFloat32x4(x[i+4:])
			c, d := archsimd.LoadFloat32x4(x[i+8:]), archsimd.LoadFloat32x4(x[i+12:])
			a.Store(y[i:])
			b.Store(y[i+4:])
			c.Store(y[i+8:])
			d.Store(y[i+12:])
		}
	}
}
