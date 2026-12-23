package gpu

type densePrefillSpan struct {
	pos, rows           int
	angles              buffer
	bidirectional       bool
	lastOnly, cacheOnly bool
	selected            []int
}

// recordDensePrefillLayer records one dense layer at the original prompt
// geometry. The returned count identifies the live residual rows after
// the optional last-layer reduction.
func (d *Decoder) recordDensePrefillLayer(r recorder, features *modelRecorders, b block, span densePrefillSpan) (int, error) {
	pos, k := span.pos, span.rows
	D, H, KVH, dk, kvDim := d.qDim, d.h, d.kvH, d.dk, d.kvDim // D = attention Q/O width (h·dk); = d.d unless head_dim decoupled
	stride := D + 2*kvDim
	rows := k
	// A fused projection stores Q, K and V in bands of the same row.
	// Rotate and split directly into the query and cache destinations
	// when the recorder supports it. Otherwise copy the rotated bands.
	e := d.recordAttnNorm(r, b, k)
	attnK, attnV, attentionStorage := b.kC, b.vC, d.kvStorage
	prefillQKV := b.wqkv
	mixedQKV := prefillQKV == nil && b.wqkvPrefill != nil && k >= b.minMixedQKVRows &&
		(b.maxMixedQKVRows == 0 || k <= b.maxMixedQKVRows)
	if mixedQKV {
		prefillQKV = b.wqkvPrefill
	}
	if e == nil && prefillQKV != nil && span.angles != nil {
		// Rows with their own rotary angles (image tiles, and the text after them)
		// rotate separate query and key copies, then fill the cache from those.
		e = firstErr(
			d.recordQKVProjWith(r, prefillQKV, b.qkvBias, k),
			d.recordQKNorm(r, b, k, stride),
			recordBarrier(r),
			r.Copy2D(d.qkv.b, 0, stride, d.q.b, 0, D, k, D),
			r.Copy2D(d.qkv.b, D, stride, d.k.b, 0, kvDim, k, kvDim),
			recordBarrier(r),
			d.recordDenseVisionRotary(r, span.angles, k),
		)
		if b.attentionSinks == nil && d.kvStorage != kvF32 && pos == 0 && d.dk <= maxF32AttentionHead {
			e = firstErr(e, r.Copy2D(d.qkv.b, D+kvDim, stride, d.v_.b, 0, kvDim, k, kvDim))
			attnK, attnV, attentionStorage = d.k.b, d.v_.b, kvF32
		}
		e = firstErr(e, d.recordKVPairCopy2D(
			r, d.k.b, 0, kvDim, d.qkv.b, D+kvDim, stride,
			b.kC, b.vC, pos*kvDim, kvDim, k, kvDim,
		))
	} else if e == nil && prefillQKV != nil {
		e = firstErr(
			d.recordQKVProjWith(r, prefillQKV, b.qkvBias, k),
			d.recordQKNorm(r, b, k, stride), // per-head QK-norm (Qwen3); no-op otherwise
		)
		split := false
		// Float32 attention can read its cache directly. Initial f16 prefill
		// also needs contiguous float32 K/V alongside the rounded cache.
		needsContiguousKV := b.attentionSinks == nil && d.kvStorage != kvF32 && pos == 0 && d.dk <= maxF32AttentionHead
		if sr, ok := r.(ropePairSplitRecorder); ok && d.kvStorage != kvQ8 && !d.noRope && !d.profiledRotary && d.rotaryDim == d.dk && d.dk%2 == 0 {
			if d.kvStorage == kvF16 {
				e = firstErr(e, sr.RoPEPairSplitF16KV(d.qkv.b, d.dinv.b, d.q.b, d.k.b, d.v_.b, b.kC, b.vC,
					k, stride, H, 0, KVH, D, dk, d.half, D+kvDim, kvDim, pos, pos*kvDim, d.posDiv))
			} else {
				e = firstErr(e, sr.RoPEPairSplitF32KV(
					d.qkv.b, d.dinv.b, d.q.b, b.kC, b.vC,
					k, stride, H, 0, KVH, D, dk, d.half, D+kvDim, kvDim, pos, pos*kvDim, d.posDiv,
				))
			}
			split = true
			if needsContiguousKV {
				attnK, attnV, attentionStorage = d.k.b, d.v_.b, kvF32
			}
		}
		if !split {
			e = firstErr(
				e,
				d.ropeQK(r, features.partial, d.qkv.b, d.rotaryInverseFor(b), k, stride, pos), // q+k bands, ONE dispatch (§T613); full ∨ partial rotary
				r.Copy2D(d.qkv.b, 0, stride, d.q.b, 0, D, k, D),
			)
			// At initial prefill, retain contiguous f32 K/V scratch for the established FlashMM
			// attention path while independently converting the same rows into the f16 decode cache.
			if needsContiguousKV {
				e = firstErr(e,
					r.Copy2D(d.qkv.b, D, stride, d.k.b, 0, kvDim, k, kvDim),
					r.Copy2D(d.qkv.b, D+kvDim, stride, d.v_.b, 0, kvDim, k, kvDim),
				)
				attnK, attnV, attentionStorage = d.k.b, d.v_.b, kvF32
			}
			e = firstErr(e, d.recordKVPairCopy2D(
				r, d.qkv.b, D, stride, d.qkv.b, D+kvDim, stride,
				b.kC, b.vC, pos*kvDim, kvDim, k, kvDim,
			))
		}
	} else if e == nil {
		rotate := func() error { return d.recordSeparateRotary(r, b, 0, k, pos) }
		if span.angles != nil {
			rotate = func() error {
				return firstErr(recordBarrier(r), d.recordDenseVisionRotary(r, span.angles, k))
			}
		}
		e = firstErr(
			d.recordSeparateQKV(r, b, k),
			rotate(),
			d.recordKVPairBlit(r, d.k.b, 0, d.v_.b, 0, b.kC, b.vC, pos*kvDim, k*kvDim),
		)
		if b.attentionSinks == nil && d.kvStorage != kvF32 && pos == 0 && d.dk <= maxF32AttentionHead {
			attnK, attnV, attentionStorage = d.k.b, d.v_.b, kvF32
		}
	}
	if span.cacheOnly {
		return rows, e
	}
	e = firstErr(
		e,
		// sq=k vs sk=pos+k: the kernel's causal offset (sk-sq = pos) makes row i attend
		// through absolute position pos+i — exactly the prefill/verify semantics.
		d.recordMHAMasked(r, features, d.q.b, attnK, attnV, d.attn.b, b.attentionSinks, k, pos+k, b.attentionWindow, attentionStorage, !span.bidirectional),
	)
	if span.lastOnly && e == nil {
		rows = d.finalProjectionRows(&b, k)
		if rows < k {
			// Move disjoint suffixes to the front of the existing scratch buffers.
			// Only the output projection, feed-forward network and final norm remain.
			e = firstErr(
				r.Blit(d.attn.b, (k-rows)*D, d.attn.b, 0, rows*D),
				r.Blit(d.dx.b, (k-rows)*d.d, d.dx.b, 0, rows*d.d),
			)
		}
	}
	e = firstErr(e,
		d.recordOProj(r, b, rows), // dx += attn·Wo (+ optional o-bias)
		d.recordFFNRows(r, features.experts, b, rows, span.selected),
	)
	return rows, e
}
