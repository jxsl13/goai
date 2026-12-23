package gpu

// Reserve a full 16-key alignment tail. Eight-key alignment can produce
// non-finite MPS results when reusing the window after a 512-row chunk.
const mlaTailRows = 15

func (d *Decoder) mlaWindowPadding(mla mlaLatentRecorder, pos, rows int) int {
	keys := pos + rows
	if rows <= 8 || keys&mlaTailRows == 0 {
		return 0
	}
	if d.mlaStreamPrefill && !d.fastCachedAttention {
		// Ordered attention above 64K is native. Below it, a missing
		// score or value pipeline can still select an MPS product.
		if keys > mlaLongMaxKeys {
			return 0
		}
		if native, ok := mla.(interface{ NativeMLAFullKeys(int, int) bool }); ok && native.NativeMLAFullKeys(rows, keys) {
			return 0
		}
	}
	// Preserve the original reduction for short prompts. MPS starts
	// at 32 query rows or 512 visible keys on DeepSeek-V2-Lite.
	pad := -keys & 7
	if rows+pad < 32 && keys < 512 {
		return pad
	}
	return -keys & mlaTailRows
}

// The compact cache has one latent and one rotary band per token. Reuse
// the ordinary attention scratch for individual spans of a mixed batch.
func (d *Decoder) setLatentDimensions() {
	d.kvDim = d.kvLoRA + d.qkRope
	d.qDim = d.h * max(d.qkHead, d.vHead)
	d.separateQKVOnly = true
}

type pagedMLARecorder interface {
	PagedMLADecode(q, compressed, latent, weights, inv, queries, out, table buffer,
		slabs []buffer, states []uint32, stride int, posDiv, scale float32) (bool, error)
}

type mlaProjectionPadder interface {
	SetMLAProjectionPadding(bool)
}

// The M2 Pro recorder pads only the private operands of expanded half products.
func (d *Decoder) enableMLAProjectionPadding(r recorder, rows int) mlaProjectionPadder {
	limit := metalBatchTile
	if d.mlaStreamPrefill && !d.fastCachedAttention {
		limit = mlaDirectPrefillRows
	}
	if !d.mlaCompact || rows <= 32 || rows > limit || rows%64 == 0 ||
		d.d != 2048 || d.h != 16 || d.kvLoRA != 512 || d.qkNope != 128 || d.qkRope != 64 {
		return nil
	}
	padder, _ := r.(mlaProjectionPadder)
	if padder != nil {
		padder.SetMLAProjectionPadding(true)
	}
	return padder
}

// Keep projections, routing and expert products batched. Only the attention
// operation depends on the individual sequence's positions and cache pages.
func (b *batchedMetalDecoder) recordMLALayers(r recorder, states []uint32, cacheOnly bool, selected []int) error {
	d := b.model
	rows := len(states) / 2
	if b.reconstructed != nil {
		return b.recordReconstructedMLA(r, states, cacheOnly, selected)
	}
	if d.mlaLongPrefill && (rows == 1024 || rows == 2048) {
		_, pos, end := mlaSpan(states, 0)
		if end == rows && pos >= mlaStreamMaxKeys && pos+rows <= mlaLongMaxKeys {
			if err := b.recordLongMLAStem(r, states); err != nil {
				return err
			}
			return b.recordMLARange(r, states, cacheOnly, selected, mlaLongStemBlocks, len(d.blocks), mlaLongMaxKeys)
		}
	}
	return b.recordMLARange(r, states, cacheOnly, selected, 0, len(d.blocks), mlaStreamMaxKeys)
}

// recordLongMLAStem processes the dense stem and first expert block in 512-row
// batches before the remaining layers share a wide attention pass.
func (b *batchedMetalDecoder) recordLongMLAStem(r recorder, states []uint32) error {
	d := b.model
	rows := len(states) / 2
	// The stem uses at most 512 latent output rows and the alignment tail.
	// A wide scratch allocation has room beyond them for the first residual
	// tile (512 x 2,048 floats). Later chunks use the front of the buffers.
	saved := d.mlaLatentOut.b
	savedOff := (metalBatchTile + mlaTailRows) * d.h * d.kvLoRA
	for start := 0; start < rows; start += metalBatchTile {
		end := start + metalBatchTile
		if start != 0 {
			if err := r.Blit(d.dx.b, start*d.d, d.dx.b, 0, metalBatchTile*d.d); err != nil {
				return err
			}
		}
		if err := recordBarrier(r); err != nil {
			return err
		}
		if err := b.recordMLARange(r, states[2*start:2*end], false, nil, 0, mlaLongStemBlocks, mlaStreamMaxKeys); err != nil {
			return err
		}
		if err := recordBarrier(r); err != nil {
			return err
		}
		dst, off := d.dx.b, start*d.d
		if start == 0 {
			dst, off = saved, savedOff
		}
		if err := r.Blit(d.dx.b, 0, dst, off, metalBatchTile*d.d); err != nil {
			return err
		}
	}
	if err := r.Blit(saved, savedOff, d.dx.b, 0, metalBatchTile*d.d); err != nil {
		return err
	}
	return recordBarrier(r)
}

func (b *batchedMetalDecoder) recordMLARange(r recorder, states []uint32, cacheOnly bool, selected []int, first, last, maxKeys int) error {
	d := b.model
	mla, ok := r.(mlaLatentRecorder)
	if !ok {
		return missingRecorderFeature(d.ops.name, "compact MLA attention")
	}
	rows := len(states) / 2
	if padder := d.enableMLAProjectionPadding(r, rows); padder != nil {
		defer padder.SetMLAProjectionPadding(false)
	}
	paged, _ := r.(pagedMLARecorder)
	if b.paged == nil || d.h != 16 || d.qkNope != 128 || d.qkRope != 64 || d.kvLoRA != 512 {
		paged = nil
	}
	if paged != nil && !pagedMLABatch(states) {
		paged = nil
	}
	for index := first; index < last; index++ {
		layer := d.blocks[index]
		if cacheOnly && index == len(d.blocks)-1 {
			if err := d.recordLatentCacheInputs(r, layer, rows); err != nil {
				return err
			}
			for start := 0; start < rows; {
				base, pos, end := mlaSpan(states, start)
				for start < end {
					slab, offset, next := b.latentRange(index, base, pos, pos+end-start)
					if err := d.appendLatentCache(r, slab, offset, start, pos, next-pos); err != nil {
						return err
					}
					start += next - pos
					pos = next
				}
			}
			return nil
		}
		if err := d.recordMLAInputs(r, layer, d.dx.b, 0, rows, false); err != nil {
			return err
		}
		direct := false
		if paged != nil {
			var err error
			direct, err = paged.PagedMLADecode(d.mlaQ.b, d.mlaComp.b, d.mlaLatent.b, layer.mlaKeyWeights,
				d.mlaInv.b, d.mlaLatentQ.b, d.mlaLatentOut.b, b.paged.table, b.paged.slabs[index],
				states, b.paged.stride, d.mlaPosDiv, d.mlaScale)
			if err != nil {
				return err
			}
		}
		if direct {
			if err := firstErr(recordBarrier(r),
				mla.ProjectMLALatents(d.mlaLatentOut.b, layer.mlaValueWeights, d.attn.b, rows, d.h, d.kvLoRA, d.vHead),
				recordBarrier(r)); err != nil {
				return err
			}
		} else {
			for start := 0; start < rows; {
				base, pos, end := mlaSpan(states, start)
				if err := b.recordMLASpan(r, mla, index, base, pos, start, end-start, maxKeys); err != nil {
					return err
				}
				start = end
			}
		}
		if err := layer.wo.recordAdd(r, d.attn.b, d.mo.b, d.dx.b, rows, d.d); err != nil {
			return err
		}
		var outputs []int
		if index == len(d.blocks)-1 {
			outputs = selected
		}
		if err := d.recordFFNRows(r, nil, layer, rows, outputs); err != nil {
			return err
		}
		if err := b.recordControl(r, index, rows); err != nil {
			return err
		}
	}
	return nil
}

// A decode batch has one row per slot. A short append can use the same
// kernels because its page table and causal end are supplied per row.
func pagedMLABatch(states []uint32) bool {
	for i := 2; i < len(states); i += 2 {
		if states[i] == states[i-2] {
			rows := len(states) / 2
			if rows > 8 || states[1] < 8192 {
				return false
			}
			_, _, end := mlaSpan(states, 0)
			return end == rows
		}
	}
	return true
}

func mlaSpan(states []uint32, start int) (base, pos, end int) {
	base, pos, end = int(states[2*start]), int(states[2*start+1]), start+1
	for end < len(states)/2 && int(states[2*end]) == base && int(states[2*end+1]) == pos+end-start {
		end++
	}
	return
}

func (b *batchedMetalDecoder) recordMLASpan(r recorder, mla mlaLatentRecorder, index, base, pos, start, n, maxKeys int) error {
	d := b.model
	layer := &d.blocks[index]
	q, comp, latent := d.mlaQ.b, d.mlaComp.b, d.mlaLatent.b
	if start != 0 {
		qWidth := d.h * d.qkHead
		if err := firstErr(
			r.Blit(q, start*qWidth, d.q.b, 0, n*qWidth),
			r.Blit(comp, start*d.kvDim, d.k.b, 0, n*d.kvDim),
			r.Blit(latent, start*d.kvLoRA, d.v_.b, 0, n*d.kvLoRA),
		); err != nil {
			return err
		}
		q, comp, latent = d.q.b, d.k.b, d.v_.b
	}
	// Rounding the query count and key count together leaves every
	// real row's causal boundary unchanged. Only the live rows are
	// projected and published. Padding stays in the private window.
	pad := d.mlaWindowPadding(mla, pos, n)
	window := b.paged != nil || base != 0 || pad > 0
	cache := layer.kC
	if window {
		cache = b.latentWindow
		if err := b.copyLatentRows(r, index, base, 0, pos, false); err != nil {
			return err
		}
	}
	if pad > 0 {
		// The last reserved rows of the allocation are permanently zero.
		if err := r.Blit(cache, (d.maxLen+mlaTailRows)*d.kvDim, cache, (pos+n)*d.kvDim, pad*d.kvDim); err != nil {
			return err
		}
	}
	if err := d.recordLatentSpan(r, mla, layer, q, comp, latent, cache, pos, n, pad, maxKeys); err != nil {
		return err
	}
	if window {
		if err := b.copyLatentRows(r, index, base, pos, pos+n, true); err != nil {
			return err
		}
	}
	width := d.h * d.vHead
	return r.Blit(d.mlaAttn.b, 0, d.attn.b, start*width, n*width)
}

// Gather a prefix or publish only the appended rows. Merge adjacent pages
// within a slab into one transfer, preserving shared prefix pages.
func (b *batchedMetalDecoder) copyLatentRows(r recorder, layer, base, start, end int, write bool) error {
	d := b.model
	for start < end {
		slab, off, next := b.latentRange(layer, base, start, end)
		src, dst := slab, b.latentWindow
		from, to := off, start*d.kvDim
		if write {
			src, dst = dst, src
			from, to = to, from
		}
		if err := r.Blit(src, from, dst, to, (next-start)*d.kvDim); err != nil {
			return err
		}
		start = next
	}
	return nil
}

// latentRange returns the longest physically contiguous part of [start,end).
func (b *batchedMetalDecoder) latentRange(layer, base, start, end int) (buffer, int, int) {
	d := b.model
	slab, off, next := d.blocks[layer].kC, base+start*d.kvDim, end
	if p := b.paged; p != nil {
		page := start / metalKVPageTokens
		pages := p.pages[base]
		part := metalKVPageTokens * d.kvDim
		slab, off = p.pageSpan(layer, pages[page], 0, part)
		off += start % metalKVPageTokens * d.kvDim
		addr := p.layout.shaderPage(pages[page])
		for page+1 < metalKVPages(end) {
			nextAddr := p.layout.shaderPage(pages[page+1])
			if nextAddr != addr+1 || nextAddr>>metalKVPageBits != addr>>metalKVPageBits {
				break
			}
			page++
			addr = nextAddr
		}
		next = min(end, (page+1)*metalKVPageTokens)
	}
	return slab, off, next
}
