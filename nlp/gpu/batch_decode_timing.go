package gpu

import (
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
)

func (b *batchIteration) decodeOrdinary(dec gpudecode.BatchedLlama, rows int) ([]int32, error) {
	before, started := b.startDecodeTiming(rows)
	next, err := dec.Decode(b.seqs[:rows], b.tokens[:rows])
	if err == nil && !started.IsZero() {
		before.Step = max(time.Nanosecond, time.Since(started))
		b.observeDecode(before)
	}
	return next, err
}

func (b *batchIteration) decodeLogits(dec gpudecode.BatchedLlama, rows int) (gpudecode.BatchLogits, error) {
	before, started := b.startDecodeTiming(rows)
	logits, err := dec.Logits(b.seqs[:rows], b.tokens[:rows])
	if err == nil && !started.IsZero() {
		before.Step = max(time.Nanosecond, time.Since(started))
		b.observeDecode(before)
	}
	return logits, err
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
