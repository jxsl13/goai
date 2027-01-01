package nn

import (
	"math"
	"unsafe"

	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/internal/parallel"
)

// AMX packs aligned Gram products directly. The ARM64 panel kernel
// also benefits on narrow matrices with partial eight-column panels.
// Bound the reduction length there to avoid large panel allocations.
func muonGramView(r, cc int) bool {
	if r >= 128 && r%32 == 0 {
		return bf16amx.Available()
	}
	return r >= 8 && r <= 32 && r%8 != 0 && cc >= 256 && cc <= 1024
}

// A 16-row projection already has the required feature-major panel
// in the transpose workspace. Replay exceptional products through
// the backend to keep its NaN payload behavior.
func muonGram16(out, xt []float64, r, k int) bool {
	if r != 16 || k < 256 || !bf16amx.Available() || uintptr(unsafe.Pointer(&xt[0]))%128 != 0 {
		return false
	}
	bf16amx.Gram16F64(&xt[0], &out[0], k)
	for _, x := range out {
		if math.IsNaN(x) {
			return false
		}
	}
	return true
}

func muonApply16(out, b, x, panel []float64, r, n int, alpha float64) bool {
	if r != 16 || n < 256 || n%32 != 0 || !bf16amx.Available() || uintptr(unsafe.Pointer(&x[0]))%256 != 0 || uintptr(unsafe.Pointer(&panel[0]))%128 != 0 {
		return false
	}
	// A is dead after forming B. Its storage can hold the packed B panel.
	bf16amx.PackTransposeF64(&panel[0], &b[0], 16, 16, 16)
	for col := 0; col < n; col += 32 {
		bf16amx.TileF64Strided(&panel[0], &x[col], &out[col], 16, n)
	}
	return muonFinish16(&x[0], &out[0], alpha, len(out))
}

// muonFinish16 updates x only if the product contains no NaNs.
// The element count is a positive multiple of eight.
//
//go:noescape
func muonFinish16(x, product *float64, alpha float64, count int) bool

// Transpose wide projections in cache-sized blocks and narrow
// adapters in strips along the rank-16 axis.
func muonTranspose(out, x []float64, r, c int) bool {
	if min(r, c) >= 128 && r%32 == 0 && c%32 == 0 {
		for row := 0; row < r; row += 32 {
			for col := 0; col < c; col += 32 {
				bf16amx.TransposeBlockF64(&out[col*r+row], &x[row*c+col], 32, 32, c, r)
			}
		}
		return true
	}
	if r == 16 && c >= 256 && c%4 == 0 {
		for j := 0; j < c; j += 128 {
			bf16amx.PackTransposeF64(&out[j*16], &x[j], 16, min(c-j, 128), c)
		}
		return true
	}
	if c == 16 && r >= 256 && r%4 == 0 {
		bf16amx.PackTransposeF64(&out[0], &x[0], r, c, c)
		return true
	}
	return false
}

// Both X·Xᵀ and its square are symmetric. Reuse bx as packed input,
// then use the dead Gram matrix to pack B for the last product.
// A NaN propagates through the full products, so a failed final check
// can replay the entire iteration with the original X still intact.
func muonWideStep(x, gram, bm, bx []float64, r, n int, a, b, c float64) bool {
	if r < 64 || r%32 != 0 || n%32 != 0 || !bf16amx.Available() {
		return false
	}
	if uintptr(unsafe.Pointer(&bx[0]))%256 != 0 || uintptr(unsafe.Pointer(&x[0]))%256 != 0 || uintptr(unsafe.Pointer(&gram[0]))%128 != 0 || (r > 512 && uintptr(unsafe.Pointer(&bm[0]))%256 != 0) {
		return false
	}
	muonGramWide(gram, x, bx, r, n)
	muonGramWide(bm, gram, bx, r, r)
	for i, v := range bm {
		bm[i] = b*gram[i] + c*v
	}
	for row := 0; row < r; row += 16 {
		bf16amx.PackTransposeF64(&gram[row*r], &bm[row*r], 16, r, r)
	}
	if r <= 512 {
		for col := 0; col < n; col += 32 {
			for row := 0; row < r; row += 16 {
				bf16amx.TileF64Strided(&gram[row*r], &x[col], &bx[row*n+col], r, n)
			}
		}
	} else {
		// B is already packed in gram. Reuse its original storage as
		// disjoint column panels so large products don't reread strided X.
		groups := min(r/32, parallel.Workers())
		parallel.Rows(groups, func(lo, hi int) {
			for group := lo; group < hi; group++ {
				panel := bm[group*r*32:][:r*32]
				first, last := (n/32)*group/groups, (n/32)*(group+1)/groups
				for col := first * 32; col < last*32; col += 32 {
					for f := range r {
						copy(panel[f*32:][:32], x[f*n+col:][:32])
					}
					for row := 0; row < r; row += 16 {
						bf16amx.TileF64(&gram[row*r], &panel[0], &bx[row*n+col], r, n)
					}
				}
			}
		})
	}
	return muonFinish16(&x[0], &bx[0], a, len(bx))
}

func muonGramWide(out, x, packed []float64, r, k int) {
	blocks := r / 32
	if r <= 512 {
		muonPackRows(x, packed, k, 0, blocks)
		muonGramRows(out, packed, r, k, 0, blocks)
		return
	}
	parallel.Rows(blocks, func(lo, hi int) { muonPackRows(x, packed, k, lo, hi) })
	parallel.Rows(blocks, func(lo, hi int) { muonGramRows(out, packed, r, k, lo, hi) })
}

func muonPackRows(x, packed []float64, k, lo, hi int) {
	for row := lo * 32; row < hi*32; row += 32 {
		for j := 0; j < k; j += 128 {
			bf16amx.PackTransposeF64(&packed[row*k+j*32], &x[row*k+j], 32, min(k-j, 128), k)
		}
	}
}

// Pair short and long rows of the lower triangle to balance the work.
func muonGramRows(out, packed []float64, r, k, lo, hi int) {
	blocks := r / 32
	for index := lo; index < hi; index++ {
		row := index / 2
		if index%2 != 0 {
			row = blocks - 1 - row
		}
		row *= 32
		for col := 0; col <= row; col += 32 {
			bf16amx.GramPanelF64(&packed[row*k], &packed[col*k], &out[row*r+col], k, r)
			bf16amx.GramPanelF64(&packed[row*k+16], &packed[col*k], &out[(row+16)*r+col], k, r)
			if col < row {
				bf16amx.TransposeBlockF64(&out[col*r+row], &out[row*r+col], 32, 32, r, r)
			}
		}
	}
}
