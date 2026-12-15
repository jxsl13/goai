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
	var fed, guesses []int
	if limit > 0 {
		var err error
		if fed, guesses, err = b.draftTokens(r, draft, limit); err != nil {
			return err
		}
	}
	var verified []int
	if len(guesses) == 0 || len(guesses) < draft.Min {
		next, err := b.decodeOrdinary(dec, 1)
		if err != nil {
			return err
		}
		verified = []int{int(next[0])}
		guesses = nil
	} else {
		window := append(make([]int, 0, len(guesses)+1), r.history[r.pos])
		window = append(window, guesses...)
		var err error
		if verified, err = dec.(lookupBatchDecoder).verifyLookup(r.seq, window); err != nil {
			return err
		}
	}
	// The draft sequence keeps history[pos] and the fed guesses the target
	// accepted.
	keep := r.pos
	if len(fed) > 0 {
		keep++
		for i, token := range fed[1:] {
			if i >= len(verified) || verified[i] != token {
				break
			}
			keep++
		}
	}
	b.emitVerified(r, verified, len(guesses), start, time.Now(), false)
	if r.draftSeq != nil && keep < r.draftLen {
		if err := draft.Decoder.(draftDecoder).truncateSequence(r.draftSeq, keep); err != nil {
			return err
		}
		r.draftLen = keep
	}
	return nil
}

// draftTokens brings the request's draft sequence up to its position and
// drafts greedily from history[pos]. fed lists the tokens appended to the
// draft sequence, starting with history[pos].
func (b *batchIteration) draftTokens(r *scheduledBatchRequest, draft *DraftModel, limit int) (fed, guesses []int, err error) {
	dd := draft.Decoder
	if r.draftSeq == nil {
		if r.draftSeq = dd.NewSequence(); r.draftSeq == nil {
			return nil, nil, nil // every draft slot is busy: decode without a draft
		}
		r.draftLen = 0
	}
	seqs := []gpudecode.BatchSequence{r.draftSeq}
	if r.draftLen > r.pos {
		if err := dd.(draftDecoder).truncateSequence(r.draftSeq, r.pos); err != nil {
			return nil, nil, err
		}
		r.draftLen = r.pos
	}
	if r.draftLen < r.pos {
		prompt := make([]int32, r.pos-r.draftLen)
		for i, token := range r.history[r.draftLen:r.pos] {
			prompt[i] = int32(token)
		}
		if _, err := dd.(gpudecode.BatchedLlamaPrefiller).Prefill(seqs, [][]int32{prompt}); err != nil {
			return nil, nil, err
		}
		r.draftLen = r.pos
	}
	token := r.history[r.pos]
	for len(guesses) < limit {
		next, p, err := draftNext(dd, seqs, token, draft.MinProbability > 0)
		if err != nil {
			return nil, nil, err
		}
		fed = append(fed, token)
		r.draftLen++
		if p < draft.MinProbability {
			break
		}
		guesses = append(guesses, next)
		token = next
	}
	return fed, guesses, nil
}

// draftNext feeds token to the draft sequence and returns its most likely
// successor. With probability set, it also returns that token's share of
// the 10 most likely tokens, as llama.cpp's top-k draft sampler sees it.
func draftNext(dd gpudecode.BatchedLlama, seqs []gpudecode.BatchSequence, token int, probability bool) (int, float32, error) {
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
	host := make([]float32, logits.Cols())
	err = logits.DownloadF32(host)
	logits.Free()
	if err != nil {
		return 0, 0, err
	}
	next, p := topKShare(host, 10)
	return next, p, nil
}

// topKShare returns the argmax and its softmax probability among the k
// largest logits.
func topKShare(logits []float32, k int) (int, float32) {
	top := make([]int, 0, k+1)
	for i, v := range logits {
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
