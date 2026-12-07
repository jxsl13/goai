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
	size := mhaAMXBackwardSize(seq, width)
	headGeo := geo
	headGeo.dm, headGeo.kvDM = width, width
	parallelWork(geo.heads, seq*seq*width, func(lo, hi int) {
		work := getMHAAMXBackwardScratch(size + 4*span)
		defer mhaAMXBackwardScratch.Put(work)
		scratch := alignF64GemmPanel(*work, size+4*span)
		x := scratch[size:]
		qh, kh, vh, gh := x[:span], x[span:2*span], x[2*span:3*span], x[3*span:4*span]
		for h := lo; h < hi; h++ {
			off := h * width
			for i := range seq {
				src, dst := i*geo.dm+off, i*width
				widen(qh[dst:], q[src:][:width])
				widen(kh[dst:], k[src:][:width])
				widen(vh[dst:], v[src:][:width])
				widen(gh[dst:], g[src:][:width])
			}
			// Float32 scores use four independent reductions. Keep that
			// order here and use AMX for the ordered adjoint products.
			scoreRow := func(out []float64, row int) float64 {
				base := row*geo.dm + off
				return mhaF32NEON.scoreRow(out, q[base:][:width], k, geo, 0, len(out), off)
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
	return true
}
