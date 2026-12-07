//go:build !goexperiment.simd

package cpu

import (
	"math"
	"sync"

	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/internal/simd"
)

const mhaAMXRows, mhaAMXCols = 16, 32

// Attention backward needs much larger workspaces than GEMM's right panels.
var mhaAMXBackwardScratch sync.Pool

// The five products use the same ascending reductions as the scalar path.
// The score and adjoint matrices belong to one worker and are reused by heads.
func mhaBackwardF64AMXCompute(q, k, v, g, dq, dk, dv []float64, geo mhaGeo) bool {
	seq, width := geo.sq, geo.dk
	// Bound the two seq×seq scratch matrices per worker.
	if seq < 256 || seq > 1024 || seq != geo.sk || seq%mhaAMXCols != 0 ||
		width < mhaAMXCols || width%mhaAMXCols != 0 || geo.rep != 1 ||
		geo.slopes != nil || geo.window != 0 || !(geo.scale > 0 && geo.scale <= 1) ||
		!mhaBoundedF64Inputs(q[:seq*geo.dm], k[:seq*geo.kvDM], v[:seq*geo.kvDM], g[:seq*geo.dm]) {
		return false
	}
	matrix, panel, left := seq*seq, seq*width, seq*mhaAMXRows
	size := 2*matrix + 2*panel + left
	parallelWork(geo.heads, seq*seq*width, func(lo, hi int) {
		need := size + 32
		work, _ := mhaAMXBackwardScratch.Get().(*[]float64)
		if work == nil {
			work = new([]float64)
		}
		if cap(*work) < need {
			*work = make([]float64, need)
		}
		defer mhaAMXBackwardScratch.Put(work)
		scratch := alignF64GemmPanel((*work)[:need], size)
		p, ds := scratch[:matrix], scratch[matrix:2*matrix]
		packedK := scratch[2*matrix : 2*matrix+panel]
		packedRight := scratch[2*matrix+panel : 2*matrix+2*panel]
		packedLeft := scratch[2*matrix+2*panel:]
		for h := lo; h < hi; h++ {
			off := h * width
			packKeys := geo.savedF64.row(h, 0) == nil
			for col := 0; col < seq; col += mhaAMXCols {
				if packKeys {
					packF64AMXPanel(packedK[col*width:], k[off:], col, mhaAMXCols, width, geo.kvDM, false)
				}
				packF64AMXPanel(packedRight[col*width:], v[off:], col, mhaAMXCols, width, geo.kvDM, false)
			}
			mhaAMXScoreAdjoint(q[off:], g[off:], p, ds, packedK, packedRight, packedLeft, geo, h)
			mhaAMXQueryGrad(k[off:], ds, dq[off:], packedLeft, packedRight, geo)
			mhaAMXKVGrad(q[off:], ds, dk[off:], packedLeft, packedRight, geo)
			mhaAMXKVGrad(g[off:], p, dv[off:], packedLeft, packedRight, geo)
		}
	})
	return true
}

// dS first holds the value adjoint dA. Each row is converted after its
// probability-weighted dot product is known.
func mhaAMXScoreAdjoint(q, g, p, ds, packedK, packedV, left []float64, geo mhaGeo, h int) {
	seq, width := geo.sq, geo.dk
	for i := 0; i < seq; i += mhaAMXRows {
		_, lastKey := geo.bounds(i + mhaAMXRows - 1)
		if geo.savedF64.row(h, i) == nil {
			packF64AMXPanel(left, q, i, mhaAMXRows, width, geo.dm, false)
			for j := 0; j < lastKey; j += mhaAMXCols {
				bf16amx.TileF64(&left[0], &packedK[j*width], &p[i*seq+j], width, seq)
			}
		}
		packF64AMXPanel(left, g, i, mhaAMXRows, width, geo.dm, false)
		for j := 0; j < lastKey; j += mhaAMXCols {
			bf16amx.TileF64(&left[0], &packedV[j*width], &ds[i*seq+j], width, seq)
		}
		for row := i; row < i+mhaAMXRows; row++ {
			_, end := geo.bounds(row)
			pr, dr := p[row*seq:][:seq], ds[row*seq:][:seq]
			if saved := geo.savedF64.row(h, row); saved != nil {
				copy(pr[:end], saved)
			} else {
				peak := math.Inf(-1)
				for j, score := range pr[:end] {
					value := score * geo.scale
					pr[j] = value
					if value > peak {
						peak = value
					}
				}
				sum := simd.ExpSumF64Exact(pr[:end], pr[:end], peak)
				for j := range pr[:end] {
					pr[j] /= sum
				}
			}
			var dot float64
			for j, a := range pr[:end] {
				dot += dr[j] * a
			}
			for j, a := range pr[:end] {
				dr[j] = geo.scale * a * (dr[j] - dot)
			}
			clear(pr[end:])
			clear(dr[end:])
		}
	}
}

func mhaAMXQueryGrad(k, ds, dq, left, right []float64, geo mhaGeo) {
	seq, width := geo.sq, geo.dk
	for d := 0; d < width; d += mhaAMXCols {
		packF64AMXPanel(right[d*seq:], k, d, mhaAMXCols, seq, geo.kvDM, true)
	}
	for i := 0; i < seq; i += mhaAMXRows {
		// All rows share a valid prefix, followed by their individual keys.
		_, common := geo.bounds(i)
		packF64AMXPanel(left, ds, i, mhaAMXRows, common, seq, false)
		for d := 0; d < width; d += mhaAMXCols {
			bf16amx.TileF64(&left[0], &right[d*seq], &dq[i*geo.dm+d], common, geo.dm)
		}
		for row := i; row < i+mhaAMXRows; row++ {
			_, end := geo.bounds(row)
			dst := dq[row*geo.dm:][:width]
			for key := common; key < end; key++ {
				d := ds[row*seq+key]
				for feature, value := range k[key*geo.kvDM:][:width] {
					dst[feature] += d * value
				}
			}
		}
	}
}

func mhaAMXKVGrad(src, coeff, dst, left, right []float64, geo mhaGeo) {
	seq, width := geo.sq, geo.dk
	for d := 0; d < width; d += mhaAMXCols {
		packF64AMXPanel(right[d*seq:], src, d, mhaAMXCols, seq, geo.dm, true)
	}
	for key := 0; key < seq; key += mhaAMXRows {
		first := 0
		if geo.causal {
			// Every query before this key tile is masked. The few masked
			// entries inside the tile are leading zeros, before any valid
			// contribution to each output's accumulation.
			first = key
		}
		packF64AMXPanel(left, coeff[first*seq:], key, mhaAMXRows, seq-first, seq, true)
		for d := 0; d < width; d += mhaAMXCols {
			bf16amx.TileF64(&left[0], &right[d*seq+first*mhaAMXCols], &dst[key*geo.kvDM+d], seq-first, geo.kvDM)
		}
	}
}
