package gpu

// The reconstructed layout keeps each slot's rectangular matrices contiguous
// so ordinary MHARect can read the entire causal prefix without gathering pages.
type metalRectKV struct{ k, v buffer }

func (b *batchedMetalDecoder) initReconstructedKV() error {
	d := b.model
	b.reconstructed = make([][]metalRectKV, len(b.slots))
	var err error
	kv := d.mkKVBuf(d.mkBuf(&err), &err)
	for slot := range b.reconstructed {
		caches := make([]metalRectKV, len(d.blocks))
		b.reconstructed[slot] = caches
		for i, layer := range d.blocks {
			if slot == 0 {
				caches[i] = metalRectKV{layer.kC, layer.vC}
				continue
			}
			caches[i] = metalRectKV{kv(d.maxLen * d.h * d.qkHead), kv(d.maxLen * d.h * d.vHead)}
			if err != nil {
				return err
			}
		}
	}
	return nil
}

// A causal span reads one slot's cache. Expert routing and projections
// after attention still share a matrix across all rows in the scheduler step.
func (b *batchedMetalDecoder) recordReconstructedMLA(r recorder, states []uint32, cacheOnly bool, selected []int) error {
	d := b.model
	rect, ok := r.(rectangularAttentionRecorder)
	if !ok {
		return missingRecorderFeature(d.ops.name, "rectangular MLA attention")
	}
	rows := len(states) / 2
	// Span widths can be ragged even when their sum is aligned. The
	// recorder checks each private expanded projection before padding it.
	if padder, ok := r.(mlaProjectionPadder); ok && d.mlaTileReconstructed && rows > 32 {
		padder.SetMLAProjectionPadding(true)
		defer padder.SetMLAProjectionPadding(false)
	}
	for i, layer := range d.blocks {
		final := i == len(d.blocks)-1
		for start := 0; start < rows; {
			slot, pos, end := mlaSpan(states, start)
			n := end - start
			x := d.dx.b
			if start > 0 {
				x = d.xn2.b
				if err := r.Blit(d.dx.b, start*d.d, x, 0, n*d.d); err != nil {
					return err
				}
			}
			kv := b.reconstructed[slot][i]
			layer.kC, layer.vC = kv.k, kv.v
			if err := d.recordReconstructedAttention(r, rect, layer, x, pos, n, final && cacheOnly); err != nil {
				return err
			}
			if start > 0 && !(final && cacheOnly) {
				if err := r.Blit(x, 0, d.dx.b, start*d.d, n*d.d); err != nil {
					return err
				}
			}
			start = end
		}
		if final && cacheOnly {
			return nil
		}
		var outputs []int
		if final {
			outputs = selected
		}
		if err := d.recordFFNRows(r, nil, layer, rows, outputs); err != nil {
			return err
		}
		if err := b.recordControl(r, i, rows); err != nil {
			return err
		}
	}
	return nil
}
