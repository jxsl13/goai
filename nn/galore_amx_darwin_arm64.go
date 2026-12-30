package nn

import (
	"unsafe"

	"github.com/jxsl13/goai/internal/bf16amx"
)

var galorePanels f64ScratchPool

// AMX loads the two operands in 128- and 256-byte groups respectively.
func alignAMXPanel(buf []float64) []float64 {
	off := int(-uintptr(unsafe.Pointer(&buf[0]))&255) / 8
	return buf[off:]
}

// Treat the longer axis as columns, transposing the views for tall
// matrices. Down computes P G, up computes Pᵀ U. Both consume features
// in ascending order, with a single FP64 accumulator per output element.
func galoreAMX[T float32 | float64](full []T, reduced, next []float64, proj [][]float64, left bool, m, n int, rate float64, up bool) bool {
	r := len(proj)
	small, wide := min(m, n), max(m, n)
	if !bf16amx.Available() || r < 16 || r%16 != 0 || small%16 != 0 || wide%32 != 0 || small < 64 || small*wide*r < 1<<20 {
		return false
	}
	rows, k := r, small
	if up {
		rows, k = small, r
	}
	ap := galorePanels.take(rows*k + 31)
	defer galorePanels.put(ap)
	a := alignAMXPanel(ap)
	for i := 0; i < rows; i += 16 {
		for f := range k {
			block := a[i*k+f*16:][:16]
			if up {
				copy(block, proj[f][i:i+16])
			} else {
				for j := range block {
					block[j] = proj[i+j][f]
				}
			}
		}
	}
	parStepRows(wide/32, rows*wide*k, func(lo, hi int) {
		buf := galorePanels.take(k*32 + 512 + 31)
		defer galorePanels.put(buf)
		scratch := alignAMXPanel(buf)
		b, tile := scratch[:k*32], scratch[k*32:]
		for c := lo * 32; c < hi*32; c += 32 {
			if left {
				for f := range k {
					dst := b[f*32:][:32]
					if up {
						copy(dst, reduced[f*wide+c:][:32])
					} else {
						src := full[f*wide+c:][:32]
						for j, x := range src {
							dst[j] = float64(x)
						}
					}
				}
			} else {
				for j := range 32 {
					start := (c + j) * k
					if up {
						for f, v := range reduced[start : start+k] {
							b[f*32+j] = v
						}
					} else {
						for f, v := range full[start : start+k] {
							b[f*32+j] = float64(v)
						}
					}
				}
			}
			for i := 0; i < rows; i += 16 {
				if left && !up {
					bf16amx.TileF64(&a[i*k], &b[0], &reduced[i*wide+c], k, wide)
					continue
				}
				bf16amx.TileF64(&a[i*k], &b[0], &tile[0], k, 32)
				if !up {
					for j := range 32 {
						dst := reduced[(c+j)*r+i:][:16]
						for h := range dst {
							dst[h] = tile[h*32+j]
						}
					}
					continue
				}
				if left {
					for h := range 16 {
						start := (i+h)*wide + c
						galoreStore(full, next, start, tile[h*32:][:32], rate)
					}
				} else {
					for j := range 32 {
						start := (c+j)*small + i
						for h := range 16 {
							v := float64(full[start+h]) - rate*tile[h*32+j]
							if next != nil {
								next[start+h] = v
							} else {
								full[start+h] = T(v)
							}
						}
					}
				}
			}
		}
	})
	return true
}
