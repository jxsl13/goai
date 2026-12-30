package nn

import (
	"math"

	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/internal/strided"
)

var qkPanels f64ScratchPool

// Float32 products are exact in FP64. Each AMX accumulator visits the
// features in the same order as the scalar probe. Limit active storage
// to one block of keys, one query panel and a single score tile per worker.
func qkPeakAMX(q, k []float32, offset, sq, sk, stride, dk int, scale float64, causal bool) (float64, bool) {
	if !bf16amx.Available() || min(sq, sk) < 64 || dk < 16 || dk > 512 {
		return 0, false
	}
	// For positive scale the largest dot gives the largest score.
	// Below 2^-724 even a nonzero FP32 dot (a multiple of 2^-298)
	// can enter the FP64 subnormal range. Preserve the original tie
	// order for signed zeros and the handling of nonfinite scales.
	if !(scale >= 0x1p-724 && scale <= math.MaxFloat64) {
		return 0, false
	}
	const qr, kr, block = 16, 32, 1024
	keyRows := (min(sk, block) + kr - 1) &^ (kr - 1)

	buf := qkPanels.take((keyRows+qr)*dk + qr*kr + 31)
	defer qkPanels.put(buf)
	scratch := alignAMXPanel(buf)
	keys := scratch[:keyRows*dk]
	query := scratch[keyRows*dk:][:qr*dk]
	scores := scratch[(keyRows+qr)*dk:][:qr*kr]

	peak := math.Inf(-1)

	for base := 0; base < sk; base += block {
		count := min(block, sk-base)
		for j := 0; j < count; j += kr {
			panel := keys[j*dk:][:kr*dk]
			n := min(kr, count-j)
			packQKPanel(panel, k, n, kr, dk, stride, (base+j)*stride+offset)
		}
		start := 0
		if causal {
			start = base
		}
		for i := start; i < sq; i += qr {
			n := min(qr, sq-i)
			packQKPanel(query, q, n, qr, dk, stride, i*stride+offset)
			end := count
			if causal {
				end = min(end, i+n-base)
			}
			for j := 0; j < end; j += kr {
				bf16amx.TileF64(&query[0], &keys[j*dk], &scores[0], dk, kr)
				if n == qr && j+kr <= end && (!causal || base+j+kr <= i+1) {
					peak = qkFullTileMax(&scores[0], peak)
					continue
				}
				for r := range n {
					valid := min(kr, end-j)
					if causal {
						valid = min(valid, i+r+1-base-j)
					}
					if valid <= 0 {
						continue
					}
					for _, v := range scores[r*kr:][:valid] {
						if v > peak {
							peak = v
						}
					}
				}
			}
		}
	}
	return (peak + 0) * scale, true
}

// qkFullTileMax reduces one complete 16 × 32 tile, ignoring NaN scores.
//
//go:noescape
func qkFullTileMax(scores *float64, peak float64) float64

func packQKPanel(dst []float64, src []float32, rows, width, dk, stride, off int) {
	if rows == width && dk%4 == 0 {
		bf16amx.PackTransposeF32(&dst[0], &src[off], width, dk, stride)
		return
	}
	if rows < width {
		clear(dst)
	}
	strided.GatherMatrix(dst, src, dk, rows, width, 1, stride, off)
}
