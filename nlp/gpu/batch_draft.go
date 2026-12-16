package gpu

import (
	"fmt"
	"math"
	"slices"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
)

// SpeculativeDraft verifies greedy drafts from a separate, smaller model
// that shares the target's vocabulary (BatchSchedulerConfig.Draft), as
// llama-server's --model-draft does.
const SpeculativeDraft SpeculativeMode = "draft"

// DraftModel configures speculative decoding with a separate draft model.
type DraftModel struct {
	// Decoder runs the draft model. It must share the target's token IDs and
	// roll sequences back after rejected drafts; the batched Metal decoder of
	// a dense (non-recurrent) model does. The scheduler closes it with the
	// target decoder.
	Decoder gpudecode.BatchedLlama
	// PrefillChunk limits tokens per call when catching up the draft
	// cache. Zero lets the draft decoder choose its own chunk size.
	PrefillChunk int
	// Max is the most tokens drafted per step. Zero uses 3, llama-server's
	// --spec-draft-n-max default.
	Max int
	// Min drops shorter drafts and decodes one token instead, as
	// --spec-draft-n-min.
	Min int
	// MinProbability ends a draft at the first token whose probability among
	// the draft model's 10 most likely tokens is lower, as --spec-draft-p-min.
	MinProbability float32
}

// draftDecoder is a decoder that can drop the end of a sequence.
type draftDecoder interface {
	canTruncate() bool
	truncateSequence(gpudecode.BatchSequence, int) error
}

func (d *DraftModel) validate(target gpudecode.BatchedLlama) error {
	if d.Decoder == nil {
		return fmt.Errorf("nlp/gpu: speculative draft mode needs a draft decoder")
	}
	if d.PrefillChunk < 0 {
		return fmt.Errorf("nlp/gpu: negative draft prefill chunk")
	}
	if d.Max < 0 || d.Min < 0 || d.Max > servingDraftTokens || math.IsNaN(float64(d.MinProbability)) || d.MinProbability < 0 || d.MinProbability > 1 {
		return fmt.Errorf("nlp/gpu: invalid draft settings: max %d, min %d, p-min %g", d.Max, d.Min, d.MinProbability)
	}
	if d.Max == 0 {
		d.Max = 3
	}
	if dd, ok := d.Decoder.(draftDecoder); !ok || !dd.canTruncate() {
		return fmt.Errorf("nlp/gpu: the draft decoder cannot roll back rejected drafts")
	}
	if _, ok := d.Decoder.(gpudecode.BatchedLlamaPrefiller); !ok {
		return fmt.Errorf("nlp/gpu: the draft decoder cannot prefill prompts")
	}
	if spec, ok := target.(lookupBatchDecoder); !ok || !spec.supportsLookup() {
		return fmt.Errorf("nlp/gpu: the target decoder cannot verify drafts")
	}
	return nil
}

// prefillDraftTarget samples the final prompt row on the target. The
// draft decoder catches up when the first generated token is consumed.
func (b *batchIteration) prefillDraftTarget(prefiller gpudecode.BatchedLlamaPrefiller) error {
	r := b.prefill[0]
	next, err := prefiller.Prefill(b.seqs, b.groups[:1])
	if err != nil {
		return err
	}
	r.pos = len(r.history)
	b.metrics.PrefillTokens += uint64(r.pos - 1)
	if err := r.ctx.Err(); err != nil {
		r.finish(err)
		return nil
	}
	if seq, ok := r.seq.(promptBatchSequence); ok && r.reusePrompt {
		seq.RememberPrompt(r.history)
		r.promptRemembered = true
	}
	b.emitToken(r, int(next[0]), nil, time.Now())
	return nil
}

// draftStep drafts up to Max tokens with the draft model, verifies them with
// one target forward and keeps the draft sequence at the accepted prefix.
func (b *batchIteration) draftStep(dec gpudecode.BatchedLlama, draft *DraftModel) error {
	r := b.ready[0]
	if err := r.ctx.Err(); err != nil {
		r.finish(err)
		return nil
	}
	start := time.Now()
	limit := min(draft.Max, b.tokenBudget-1, r.end-len(r.history)-1, cap(r.stream.tokens)-len(r.stream.tokens)-1,
		dec.Ctx()-r.pos-1, draft.Decoder.Ctx()-r.pos-1)
	proposed := 0
	if limit >= max(1, draft.Min) {
		// A compatible vocabulary may have up to 128 more padding IDs on
		// either side. Never feed the target the draft's extra IDs, nor
		// the draft the target's.
		var err error
		proposed, err = b.draftTokens(r, draft, limit, decoderVocabulary(dec), decoderVocabulary(draft.Decoder))
		if err != nil {
			return err
		}
	}
	var verified []int
	if proposed < max(1, draft.Min) {
		next, err := b.decodeOrdinary(dec, 1)
		if err != nil {
			return err
		}
		verified = []int{int(next[0])}
		proposed = 0
	} else {
		var err error
		verified, err = dec.(lookupBatchDecoder).verifyLookup(r.seq, b.draftWindow[:proposed+1])
		if err != nil {
			return err
		}
	}
	b.emitVerified(r, verified, proposed, start, time.Now(), false)
	// The target position includes the input and accepted guesses. Trim
	// any rejected suffix the draft has already consumed.
	if r.draftSeq != nil && r.pos < r.draftLen {
		if err := draft.Decoder.(draftDecoder).truncateSequence(r.draftSeq, r.pos); err != nil {
			return err
		}
		r.draftLen = r.pos
	}
	return nil
}

// decoderVocabulary is the number of token IDs a decoder accepts, or
// math.MaxInt when it does not say.
func decoderVocabulary(dec gpudecode.BatchedLlama) int {
	switch d := dec.(type) {
	case *batchedMetalDecoder:
		return d.model.v
	case *singleDecoder:
		return d.dec.v
	}
	return math.MaxInt
}

// draftTokens catches up the draft's KV and writes the current input
// followed by its proposed successors into the verification window. It
// drafts nothing while the history holds a token the draft vocabulary
// lacks, so the request then decodes without drafts.
func (b *batchIteration) draftTokens(r *scheduledBatchRequest, draft *DraftModel, limit, vocab, draftVocab int) (int, error) {
	from := 0
	if r.draftSeq != nil {
		from = min(r.draftLen, r.pos)
	}
	for _, token := range r.history[from : r.pos+1] {
		if uint(token) >= uint(draftVocab) {
			return 0, nil
		}
	}
	dd := draft.Decoder
	if r.draftSeq == nil {
		if cached, ok := dd.(*batchedMetalDecoder); ok && r.reusePrompt && r.pos+1 == r.promptLen {
			// A fully cached draft can skip the first prediction. The
			// target emits its own token and drafting resumes from it.
			r.draftSeq = cached.newSequenceForPrefix(r.history[:r.promptLen], false)
		} else if cached, ok := dd.(promptBatchDecoder); ok && r.reusePrompt {
			r.draftSeq = cached.NewSequenceForPrompt(r.history[:r.pos+1])
		} else {
			r.draftSeq = dd.NewSequence()
		}
		if r.draftSeq == nil {
			return 0, nil
		}
		r.draftLen = r.draftSeq.Len()
		if r.draftLen == r.pos+1 {
			return 0, nil
		}
	}
	seqs := []gpudecode.BatchSequence{r.draftSeq}
	if r.draftLen > r.pos {
		if err := dd.(draftDecoder).truncateSequence(r.draftSeq, r.pos); err != nil {
			return 0, err
		}
		r.draftLen = r.pos
	}
	for r.draftLen < r.pos {
		if r.ctx != nil && r.ctx.Err() != nil {
			return 0, r.ctx.Err()
		}
		n := r.pos - r.draftLen
		if draft.PrefillChunk > 0 {
			n = min(n, draft.PrefillChunk)
		}
		b.draftPrompt = slices.Grow(b.draftPrompt[:0], n)[:n]
		for i, token := range r.history[r.draftLen : r.draftLen+n] {
			b.draftPrompt[i] = int32(token)
		}
		if err := cacheBatchPrompts(dd.(gpudecode.BatchedLlamaPrefiller), seqs, [][]int32{b.draftPrompt}); err != nil {
			return 0, err
		}
		r.draftLen += n
	}
	b.draftWindow[0] = r.history[r.pos]
	for i := range limit {
		next, p, err := b.draftNext(dd, seqs, b.draftWindow[i], draft.MinProbability > 0)
		if err != nil {
			return 0, err
		}
		r.draftLen++
		if uint(next) >= uint(vocab) || p < draft.MinProbability {
			return i, nil
		}
		b.draftWindow[i+1] = next
	}
	return limit, nil
}

// draftNext feeds token to the draft sequence and returns its most likely
// successor. With probability set, it also returns that token's share of
// the 10 most likely tokens, as llama.cpp's top-k draft sampler sees it.
func (b *batchIteration) draftNext(dd gpudecode.BatchedLlama, seqs []gpudecode.BatchSequence, token int, probability bool) (int, float32, error) {
	if !probability {
		next, err := dd.Decode(seqs, []int32{int32(token)})
		if err != nil {
			return 0, 0, err
		}
		return int(next[0]), 1, nil
	}
	logits, err := dd.Logits(seqs, []int32{int32(token)})
	if err != nil {
		return 0, 0, err
	}
	defer logits.Free()
	const k = 10
	n := logits.Cols()
	if n < 1 || logits.Rows() != 1 {
		return 0, 0, fmt.Errorf("nlp/gpu: invalid draft logits shape")
	}
	if l, ok := logits.(*metalBatchLogits); ok && !deviceTopKSamplingDisabled() {
		if top, ok := l.buf.(deviceTopKIntoer); ok {
			count := min(k, n)
			b.maskedIDs = slices.Grow(b.maskedIDs[:0], count)[:count]
			b.host = slices.Grow(b.host[:0], count)[:count]
			if err := top.TopKNInto(n, b.maskedIDs, b.host); err != nil {
				return 0, 0, err
			}
			var sum float64
			for _, v := range b.host {
				sum += math.Exp(float64(v - b.host[0]))
			}
			return int(b.maskedIDs[0]), float32(1 / sum), nil
		}
	}
	b.host = slices.Grow(b.host[:0], n)[:n]
	if err := logits.DownloadF32(b.host); err != nil {
		return 0, 0, err
	}
	next, p := topKShare(b.host, k)
	return next, p, nil
}

// topKShare returns the argmax and its softmax probability among the k
// largest logits.
func topKShare(logits []float32, k int) (int, float32) {
	top := make([]int, 0, k+1)
	for i, v := range logits {
		if len(top) == k && v <= logits[top[k-1]] {
			continue
		}
		at, _ := slices.BinarySearchFunc(top, v, func(j int, v float32) int {
			switch {
			case logits[j] > v:
				return -1
			case logits[j] < v:
				return 1
			}
			return -1 // keep the earlier index first among ties
		})
		if at < k {
			top = slices.Insert(top, at, i)
			if len(top) > k {
				top = top[:k]
			}
		}
	}
	var sum float64
	for _, j := range top {
		sum += math.Exp(float64(logits[j] - logits[top[0]]))
	}
	return top[0], float32(1 / sum)
}
