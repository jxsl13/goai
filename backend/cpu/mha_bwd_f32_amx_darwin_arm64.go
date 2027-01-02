//go:build !goexperiment.simd

package cpu

import "github.com/jxsl13/goai/internal/bf16amx"

func init() {
	if bf16amx.Available() {
		mhaBackwardF32AMX = mhaBackwardF32AMXCompute
	}
}

func mhaBackwardF32AMXCompute(q, k, v, g, dq, dk, dv []float32, geo mhaGeo) bool {
	seq, width := geo.sq, geo.dk
	// Two dense adjoint matrices per worker made the 1,024-token route
	// substantially more memory intensive than the streaming backward.
	if seq > 512 || !mhaAMXBackwardGeometry(geo) ||
		!mhaFiniteInputs(q[:seq*geo.dm], k[:seq*geo.kvDM], v[:seq*geo.kvDM], g[:seq*geo.dm]) {
		return false
	}
	span := seq * width
	// FP32 attention rounds only after summing per-head FP64
	// partials. Keep each head independent until that reduction.
	var pk, pv []float64
	if geo.rep > 1 {
		cells := geo.heads * span
		work := getF64Raw(2*cells + 32)
		defer putF64(work)
		aligned := alignF64GemmPanel(*work, 2*cells)
		pk, pv = aligned[:cells], aligned[cells:]
	}
	size := mhaAMXBackwardSize(seq, width)
	tiledScores := width >= 4*mhaAMXRows
	need := size + 4*span
	if tiledScores {
		need += mhaAMXRows * width
		if geo.rep == 1 {
			need += span + 4*mhaAMXRows*seq
		}
	}
	headGeo := geo
	headGeo.dm, headGeo.kvDM = width, width
	parallelWork(geo.heads, seq*seq*width, func(lo, hi int) {
		work := getMHAAMXBackwardScratch(need)
		defer mhaAMXBackwardScratch.Put(work)
		scratch := alignF64GemmPanel(*work, need)
		x := scratch[size:]
		qh, kh, vh, gh := x[:span], x[span:2*span], x[2*span:3*span], x[3*span:4*span]
		for h := lo; h < hi; h++ {
			off, ko := h*width, h/geo.rep*width
			for i := range seq {
				src, dst := i*geo.dm+off, i*width
				widen(qh[dst:], q[src:][:width])
				widen(kh[dst:], k[i*geo.kvDM+ko:][:width])
				widen(vh[dst:], v[i*geo.kvDM+ko:][:width])
				widen(gh[dst:], g[src:][:width])
			}
			// Float32 scores use four independent reductions. Keep that
			// order here and use AMX for the ordered adjoint products.
			scoreRow := func(out []float64, row int) float64 {
				base := row*geo.dm + off
				return mhaF32NEON.scoreRow(out, q[base:][:width], k, geo, 0, len(out), ko)
			}
			if geo.rep > 1 {
				keys, values := pk[h*span:][:span], pv[h*span:][:span]
				if tiledScores {
					scoreRow = mhaTiledScoreRows(q[off:], k[ko:], x[4*span:], keys, values, geo)
				}
				mhaAMXBackwardHead(qh, kh, vh, gh, vh, keys, values, scratch[:size], headGeo, h, scoreRow)
				for i := range seq {
					dst := dq[i*geo.dm+off:][:width]
					for j, v := range vh[i*width:][:width] {
						dst[j] = float32(v)
					}
				}
				continue
			}
			if tiledScores {
				lanes := x[4*span+mhaAMXRows*width:]
				scoreRow = mhaTiledScoreRows(q[off:], k[ko:], x[4*span:], lanes[:span], lanes[span:], geo)
			}
			// The head computes dQ, dK and dV in this order. Each
			// gradient can reuse an input after its final read.
			mhaAMXBackwardHead(qh, kh, vh, gh, vh, kh, qh, scratch[:size], headGeo, h, scoreRow)
			for i := range seq {
				src, dst := i*width, i*geo.dm+off
				qRow, kRow, vRow := dq[dst:][:width], dk[dst:][:width], dv[dst:][:width]
				for d := range qRow {
					qRow[d], kRow[d], vRow[d] = float32(vh[src+d]), float32(kh[src+d]), float32(qh[src+d])
				}
			}
		}
	})
	if geo.rep > 1 {
		mhaReduceHeadPartials(dk, dv, pk, pv, geo)
	}
	return true
}

// Grouped attention lends the dK and dV partial buffers to the score
// computation until the adjoint is complete. Other heads use scratch.
// Like dot4T, reduce features 0,4,... separately from 1,5,... and so on.
func mhaTiledScoreRows(q, k []float32, queries, keys, scores []float64, geo mhaGeo) func([]float64, int) float64 {
	const rows, cols = mhaAMXRows, mhaAMXCols
	seq, width := geo.sq, geo.dk
	laneWidth, cells := width/4, rows*seq
	for j := 0; j < seq; j += cols {
		packF32AMXAttentionLanes(&keys[j*width], &k[j*geo.kvDM], cols, width, geo.kvDM)
	}
	return func(out []float64, row int) float64 {
		if row%rows == 0 {
			packF32AMXAttentionLanes(&queries[0], &q[row*geo.dm], rows, width, geo.dm)
			_, end := geo.bounds(row + rows - 1)
			for lane := range 4 {
				for j := 0; j < end; j += cols {
					bf16amx.TileF64(&queries[lane*laneWidth*rows], &keys[j*width+lane*laneWidth*cols], &scores[lane*cells+j], laneWidth, seq)
				}
			}
		}
		off := row % rows * seq
		copy(out, scores[off:][:len(out)])
		return scaleAMXAttentionScores(out, scores[off+cells:], scores[off+2*cells:], scores[off+3*cells:], geo.scale)
	}
}
