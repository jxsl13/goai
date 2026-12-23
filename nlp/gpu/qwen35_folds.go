package gpu

import (
	"fmt"
)

// qwen35Folds holds what a verification pass leaves for later. The pass reads
// the recurrent states without changing them and keeps each layer's scan
// inputs. Once the accepted rows are known, the next pass first runs the scan
// over those rows. A rejected draft then costs no more than an accepted one,
// and no copy of the states is needed.
type qwen35Folds struct {
	records []qwen35Scratch // per layer; only the scan inputs are set
	buffers []buffer
	out     buffer // scan output, unused
	// Inputs of the Qwen4 n-gram histories.
	conv, tokens buffer
	rows         [][4]uint32
	// A recorded fold stays listed until the next verification. If its
	// submission fails, the states of these slots are unknown.
	recorded bool
}

func (f *qwen35Folds) reserve(d *Decoder) error {
	if f.records != nil {
		return nil
	}
	q := d.qwen35
	add := func(n int) (buffer, error) {
		b, err := d.ops.scratchBuffer(batchedLookupRows * n)
		if err == nil {
			f.buffers = append(f.buffers, b)
		}
		return b, err
	}
	records := make([]qwen35Scratch, len(d.blocks))
	for i, layer := range d.blocks {
		if layer.dnet == nil {
			continue
		}
		record := &records[i]
		for j, field := range record.fields() {
			if field != &record.qkv && field != &record.k && field != &record.v && field != &record.decay && field != &record.beta {
				continue
			}
			b, err := add(q.widths[j])
			if err != nil {
				f.release()
				return err
			}
			*field = b
		}
	}
	out, err := add(q.valueHeads * 128)
	if err != nil {
		f.release()
		return err
	}
	if q4 := q.qwen4; q4 != nil && q4.history != nil {
		if f.conv, err = add(q4.widths[qwen4Conv]); err == nil {
			f.tokens, err = add(q4.widths[qwen4Tokens])
		}
		if err != nil {
			f.release()
			return err
		}
	}
	f.out, f.records = out, records
	return nil
}

func (f *qwen35Folds) release() {
	for _, b := range f.buffers {
		b.Release()
	}
	*f = qwen35Folds{}
}

// layerScratch directs the scan inputs of a verified layer to its records.
func (b qwen35DeltaBatch) layerScratch(s qwen35Scratch, layer int) qwen35Scratch {
	if b.records == nil {
		return s
	}
	kept := b.records[layer]
	s.qkv, s.k, s.v, s.decay, s.beta = kept.qkv, kept.k, kept.v, kept.decay, kept.beta
	return s
}

// foldRows notes the accepted rows of the last verification pass.
func (b *batchedMetalDecoder) foldRows(spans []metalTokenSpan) {
	f := &b.folds
	f.rows, f.recorded = f.rows[:0], false
	if f.records == nil {
		return
	}
	for _, span := range spans {
		f.rows = append(f.rows, span.fields())
	}
}

// recordFolds advances the states over the noted rows. Every pass over the
// recurrent layers starts with it.
func (b *batchedMetalDecoder) recordFolds(r recorder, gd qwen35BatchRecorder) error {
	f, q := &b.folds, b.model.qwen35
	if f.recorded || len(f.rows) == 0 {
		return nil
	}
	f.recorded = true
	last := f.rows[len(f.rows)-1]
	rows := int(last[0] + last[1])
	width := (2*q.keyHeads + q.valueHeads) * 128
	for i, layer := range b.model.blocks {
		n, s := layer.dnet, f.records[i]
		if n == nil {
			continue
		}
		stride := width
		if n.z == nil {
			stride += q.valueHeads * 128
		}
		if q.taps > 1 {
			if err := gd.GatedDeltaHistory(s.qkv, n.history[0], q.taps-1, width, stride, f.rows); err != nil {
				return err
			}
		}
		// Only the output depends on the queries.
		if err := gd.GatedDeltaSpans128(s.k, s.k, s.v, s.decay, s.beta, n.state, f.out, rows, q.keyHeads, q.valueHeads, f.rows); err != nil {
			return err
		}
	}
	if f.conv != nil {
		return q.qwen4.advanceNGrams(r, gd, f.conv, f.tokens, f.rows)
	}
	return recordBarrier(r)
}

// settleFolds advances the states in a submission of its own, before they
// are copied or replaced.
func (b *batchedMetalDecoder) settleFolds() error {
	if b.folds.recorded || len(b.folds.rows) == 0 {
		return nil
	}
	r, err := b.model.ops.newRecorder()
	if err != nil {
		return err
	}
	defer r.Free()
	gd, ok := r.(qwen35BatchRecorder)
	if !ok {
		return fmt.Errorf("nlp/gpu: Metal recorder lacks Qwen3.5 batch operations")
	}
	if err := firstErr(b.recordFolds(r, gd), r.Finish()); err != nil {
		b.invalidateRecurrent(0)
		return err
	}
	return nil
}

// dropFolded forgets the slots whose states a failed submission may have
// left between two positions.
func (b *batchedMetalDecoder) dropFolded() {
	f := &b.folds
	if !f.recorded {
		return
	}
	for _, row := range f.rows {
		slot := int(row[2])
		b.dropSlotPrefix(slot)
		if seq := b.slots[slot]; seq != nil {
			b.dropSequence(seq)
		}
	}
	f.rows = f.rows[:0]
}

// copySlotState saves or restores the recurrent state of one slot.
func (b *batchedMetalDecoder) copySlotState(data buffer, slot int, restore bool) error {
	return firstErr(b.settleFolds(), b.model.copyQwen35State(data, slot, 0, false, restore))
}
