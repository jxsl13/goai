package gpu

import (
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/nlp"
)

// SpeculativeMode selects a scheduler's draft policy.
type SpeculativeMode string

const (
	// SpeculativeOff uses ordinary decoding.
	SpeculativeOff SpeculativeMode = "off"
	// SpeculativeAuto uses prompt lookup when recent copy windows pay for themselves.
	SpeculativeAuto SpeculativeMode = "auto"
	// SpeculativePromptLookup verifies recurring prompt text without adaptive gating.
	SpeculativePromptLookup SpeculativeMode = "prompt-lookup"
)

const (
	servingDraftTokens = 24
	servingNgramTokens = 8
)

type lookupBatchDecoder interface {
	supportsLookup() bool
	verifyLookup(gpudecode.BatchSequence, []int) ([]int, error)
}

func (b *batchIteration) lookupStep(dec gpudecode.BatchedLlama, mode SpeculativeMode) error {
	r := b.ready[0]
	if err := r.ctx.Err(); err != nil {
		r.finish(err)
		return nil
	}
	generated := len(r.history) - r.promptLen
	limit := min(servingDraftTokens, b.tokenBudget-1, r.end-len(r.history)-1, cap(r.stream.tokens)-len(r.stream.tokens)-1)
	gate := r.lookup
	adaptive := mode == SpeculativeAuto
	start := time.Now()

	var guesses []int
	if generated > 0 && limit > 0 && (!adaptive || gate.needsLookup(generated)) {
		guesses = nlp.NgramLookup(r.history, servingNgramTokens, limit)
	}
	if adaptive && limit > 0 {
		guesses = gate.draft(guesses, generated)
		guesses = guesses[:min(limit, len(guesses))]
	}
	if len(guesses) == 0 {
		next, err := dec.Decode(b.seqs[:1], b.tokens[:1])
		if err != nil {
			return err
		}
		if err := r.ctx.Err(); err != nil {
			r.finish(err)
			return nil
		}
		r.pos++
		now := time.Now()
		if adaptive {
			gate.observePlain(int(next[0]), now.Sub(start))
		}
		b.emitToken(r, int(next[0]), nil, now)
		return nil
	}

	var scratch [servingDraftTokens + 1]int
	window := append(scratch[:1], guesses...)
	window[0] = r.history[r.pos]
	verified, err := dec.(lookupBatchDecoder).verifyLookup(r.seq, window)
	if err != nil {
		return err
	}
	now := time.Now()
	r.stream.proposed.Add(int64(len(guesses)))
	if adaptive {
		gate.observeDraft(generated+len(verified), len(verified), now.Sub(start))
	}
	for i, token := range verified {
		if err := r.ctx.Err(); err != nil {
			r.finish(err)
			break
		}
		r.pos++
		if i+1 < len(verified) {
			r.stream.accepted.Add(1)
		}
		b.emitToken(r, token, nil, now)
		if r.seq == nil {
			break
		}
	}
	return nil
}
