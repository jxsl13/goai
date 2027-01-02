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
	if !mhaAMXBackwardGeometry(geo) ||
		!mhaBoundedF64Inputs(q[:seq*geo.dm], k[:seq*geo.kvDM], v[:seq*geo.kvDM], g[:seq*geo.dm]) {
		return false
	}
	// Keep the score keys packed across query blocks.
	size := mhaAMXBackwardSize(seq, width) + seq*width
	parallelWork(geo.heads/geo.rep, geo.rep*seq*seq*width, func(lo, hi int) {
		work := getMHAAMXBackwardScratch(size)
		defer mhaAMXBackwardScratch.Put(work)
		scratch := alignF64GemmPanel(*work, size)
		// Each task owns disjoint KV columns. Continue their FP64 sums
		// in ascending query head order, including across saved rows.
		for kv := lo; kv < hi; kv++ {
			ko := kv * width
			for r := range geo.rep {
				h := kv*geo.rep + r
				off := h * width
				mhaAMXBackwardHeadAccum(q[off:], k[ko:], v[ko:], g[off:], dq[off:], dk[ko:], dv[ko:], scratch, geo, h, nil, r != 0)
			}
		}
	})
	return true
}

func mhaAMXBackwardGeometry(geo mhaGeo) bool {
	if geo.rep > 1 {
		return geo.sq <= 512 && mhaAMXBackwardMin(geo, 128)
	}
	return mhaAMXBackwardMin(geo, 256)
}

func mhaAMXBackwardMin(geo mhaGeo, minimum int) bool {
	seq, width := geo.sq, geo.dk
	return seq >= minimum && seq <= 1024 && seq == geo.sk && seq%mhaAMXCols == 0 &&
		width >= mhaAMXCols && width%mhaAMXCols == 0 && geo.rep > 0 && geo.heads%geo.rep == 0 &&
		geo.slopes == nil && geo.window == 0 && geo.scale > 0 && geo.scale <= 1
}

func mhaAMXBackwardSize(seq, width int) int {
	return 2*seq*seq + seq*width + seq*mhaAMXRows
}

func getMHAAMXBackwardScratch(size int) *[]float64 {
	need := size + 32
	work, _ := mhaAMXBackwardScratch.Get().(*[]float64)
	if work == nil {
		work = new([]float64)
	}
	if cap(*work) < need {
		*work = make([]float64, need)
	}
	*work = (*work)[:need]
	return work
}

func halfMHAHeadAMX(q, k, v, up, dq, dk, dv []float64, g mhaGeo, add bool) bool {
	if !mhaAMXBackwardMin(g, 128) || !mhaBoundedF64Inputs(q, k, v, up) {
		return false
	}
	size := mhaAMXBackwardSize(g.sq, g.dk) + g.sq*g.dk
	work := getMHAAMXBackwardScratch(size)
	defer mhaAMXBackwardScratch.Put(work)
	mhaAMXBackwardHeadAccum(q, k, v, up, dq, dk, dv, alignF64GemmPanel(*work, size), g, 0, nil, add)
	return true
}

// scoreRow, when supplied, fills a row with scaled scores and returns its
// maximum. Each gradient is written after the last read of the input it
// may replace: dQ for v, dK for k, and dV for q.
func mhaAMXBackwardHead(q, k, v, g, dq, dk, dv, scratch []float64, geo mhaGeo, h int, scoreRow func([]float64, int) float64) {
	mhaAMXBackwardHeadAccum(q, k, v, g, dq, dk, dv, scratch, geo, h, scoreRow, false)
}

// Shared KV gradients resume from the preceding query head's accumulator.
func mhaAMXBackwardHeadAccum(q, k, v, g, dq, dk, dv, scratch []float64, geo mhaGeo, h int, scoreRow func([]float64, int) float64, add bool) {
	seq, width := geo.sq, geo.dk
	matrix, panel := seq*seq, seq*width
	p, ds := scratch[:matrix], scratch[matrix:2*matrix]
	panels := scratch[2*matrix:]
	var packedK []float64
	if scoreRow == nil {
		packedK, panels = panels[:panel], panels[panel:]
	}
	packedRight, packedLeft := panels[:panel], panels[panel:]
	packKeys := packedK != nil && geo.savedF64.row(h, 0) == nil
	for col := 0; col < seq; col += mhaAMXCols {
		if packKeys {
			packF64AMXPanel(packedK[col*width:], k, col, mhaAMXCols, width, geo.kvDM, false)
		}
		packF64AMXPanel(packedRight[col*width:], v, col, mhaAMXCols, width, geo.kvDM, false)
	}
	mhaAMXScoreAdjoint(q, g, p, ds, packedK, packedRight, packedLeft, geo, h, scoreRow)
	mhaAMXQueryGrad(k, ds, dq, packedLeft, packedRight, geo)
	mhaAMXKVGrad(q, ds, dk, packedLeft, packedRight, geo, add)
	mhaAMXKVGrad(g, p, dv, packedLeft, packedRight, geo, add)
}

// dS first holds the value adjoint dA. Each row is converted after its
// probability-weighted dot product is known.
func mhaAMXScoreAdjoint(q, g, p, ds, packedK, packedV, left []float64, geo mhaGeo, h int, scoreRow func([]float64, int) float64) {
	seq, width := geo.sq, geo.dk
	for i := 0; i < seq; i += mhaAMXRows {
		_, lastKey := geo.bounds(i + mhaAMXRows - 1)
		if scoreRow == nil && geo.savedF64.row(h, i) == nil {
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
				if scoreRow != nil {
					peak = scoreRow(pr[:end], row)
				} else {
					for j, score := range pr[:end] {
						value := score * geo.scale
						pr[j] = value
						if value > peak {
							peak = value
						}
					}
				}
				sum := simd.ExpSumF64Exact(pr[:end], pr[:end], peak)
				divideAttentionRow(pr[:end], sum)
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
			if end > common {
				mhaWeightedValuesF64NEON(&dq[row*geo.dm], &k[common*geo.kvDM],
					&ds[row*seq+common], width, geo.kvDM, end-common, true)
			}
		}
	}
}

func mhaAMXKVGrad(src, coeff, dst, left, right []float64, geo mhaGeo, add bool) {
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
			if add {
				bf16amx.TileF64Add(&left[0], &right[d*seq+first*mhaAMXCols], &dst[key*geo.kvDM+d], seq-first, geo.kvDM)
			} else {
				bf16amx.TileF64(&left[0], &right[d*seq+first*mhaAMXCols], &dst[key*geo.kvDM+d], seq-first, geo.kvDM)
			}
		}
	}
}
