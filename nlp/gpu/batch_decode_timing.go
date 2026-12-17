package gpu

import (
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
)

func (b *batchIteration) decodeOrdinary(dec gpudecode.BatchedLlama, rows int) ([]int32, error) {
	before, started := b.startDecodeTiming(rows)
	next, err := dec.Decode(b.seqs[:rows], b.tokens[:rows])
	if err == nil && rows == 1 {
		b.rememberRow(nil)
	}
	if err == nil && !started.IsZero() {
		before.Step = max(time.Nanosecond, time.Since(started))
		b.observeDecode(before)
	}
	return next, err
}

// decodeSampled includes token selection in the observed step, just as
// Decode includes the argmax for greedy requests. Capture positions before
// emit advances them and publish only after the logits were consumed.
func (b *batchIteration) decodeSampled(dec gpudecode.BatchedLlama, rows int) error {
	before, started := b.startDecodeTiming(rows)
	logits, err := dec.Logits(b.seqs[:rows], b.tokens[:rows])
	if err != nil {
		return err
	}
	if rows == 1 {
		b.rememberRow(logits)
	}
	if err := b.emit(nil, logits, false); err != nil {
		return err
	}
	if !started.IsZero() {
		before.Step = max(time.Nanosecond, time.Since(started))
		b.observeDecode(before)
	}
	return nil
}

func (b *batchIteration) startDecodeTiming(rows int) (DecodeTiming, time.Time) {
	if b.observeDecode == nil {
		return DecodeTiming{}, time.Time{}
	}
	sample := DecodeTiming{Streams: rows}
	for _, request := range b.ready[:rows] {
		sample.KVTokens += request.pos
	}
	return sample, time.Now()
}
