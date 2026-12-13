package gpu

import (
	"fmt"
	"math/rand/v2"
	"time"

	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/nlp"
)

// WithPromptLookup enables adaptive prompt lookup in [Decoder.Generate] for
// Qwen3.5-family Metal decoders with greedy, history-independent sampling.
func WithPromptLookup() nlp.GenerateOption {
	return func(c *generation.Config) { c.PromptLookup = true }
}

// PromptLookupGenerate decodes with prompt-lookup (n-gram) speculative decoding (Yang et al. 2023
// LLMA / Saxena, §R89) on a batched decoder (§T426): NO draft model — each round the candidate
// continuation is copied from the running sequence's own history (nlp.NgramLookup), the target
// verifies the whole window in one batched StepN and emits only target-verified
// tokens. Floating-point differences between batch and decode kernels can affect
// close sampling decisions. The speedup comes from tasks whose output repeats the input — summarization, RAG,
// code editing. When no n-gram recurs, rounds degrade to plain single-token steps. maxNgram≤0
// defaults to 3, draftLen≤0 to 10. Returns prompt+generated ids and the accept stats.
// Qwen3.5 checkpoints its recurrent state for each speculative window.
// Greedy Qwen3.5 decoding checks proposal quality during ordinary steps and
// pauses speculative windows when their measured cost exceeds their gain.
// History-dependent penalties on Qwen3.5 use ordinary generation.
// [nlp.WithEOS] and [nlp.WithTokenCallback] observe only emitted tokens.
func PromptLookupGenerate(target Stepper, prompt []int, maxNew, maxNgram, draftLen int, s *nlp.Sampler, seed uint64, opts ...nlp.GenerateOption) ([]int, nlp.SpecStats, error) {
	return promptLookupGenerate(target, prompt, maxNew, maxNgram, draftLen, s, seed, false, generation.Resolve(opts))
}

func promptLookupGenerate(target Stepper, prompt []int, maxNew, maxNgram, draftLen int, s *nlp.Sampler, seed uint64, commitFinal bool, control generation.Config) ([]int, nlp.SpecStats, error) {
	var stats nlp.SpecStats
	if len(prompt) == 0 {
		return nil, stats, fmt.Errorf("nlp/gpu: PromptLookupGenerate needs a non-empty prompt")
	}
	if d, ok := target.(*Decoder); ok && d.qwen35 != nil && samplerUsesHistory(s) {
		out, err := d.generate(prompt, 0, maxNew, s, nil, control)
		return out, stats, err
	}
	rollback, err := newSpeculativeRollback(target)
	if err != nil {
		return nil, stats, err
	}
	defer rollback.release()
	if maxNgram <= 0 {
		maxNgram = 3
	}
	if draftLen <= 0 {
		draftLen = 10
	}
	rng := rand.New(rand.NewPCG(seed, 0x9e3779b9))
	out, err := beginSpeculativeTarget(target, prompt, maxNew, s, rng)
	if err != nil {
		return nil, stats, err
	}
	gen := len(out) - len(prompt)
	if gen > 0 && control.Stop(out[len(prompt)], s) {
		return out, stats, nil
	}
	finish := func(out []int) error {
		if commitFinal && len(out) > len(prompt) {
			return rollback.decoder.stepCache(out[len(out)-1], len(out)-1)
		}
		return nil
	}
	if gen >= maxNew || (rollback.decoder != nil && gen == 0) {
		return out, stats, finish(out)
	}
	v := target.Vocab()

	pos := len(out) - 1
	lastTok := out[pos]
	verifier := newGreedyVerifier(target)
	greedy := s.Temperature <= 0
	var gate *promptLookupGate
	if rollback.decoder != nil && greedy {
		gate = &promptLookupGate{}
	}

	for gen < maxNew {
		// guesses copied from the sequence's own history; the guessed continuation follows lastTok,
		// so the lookup runs on out (which ends with lastTok).
		limit := draftLen
		if greedy {
			limit = min(limit, maxNew-gen-1)
		}
		var guesses []int
		if limit > 0 && (gate == nil || gate.needsLookup(gen)) {
			guesses = nlp.NgramLookup(out, maxNgram, limit)
		}
		if gate != nil {
			guesses = gate.draft(guesses, gen)
			guesses = guesses[:min(limit, len(guesses))]
		}
		k := 1 + len(guesses)
		if pos+k > target.Ctx() {
			k = target.Ctx() - pos
		}
		if k < 1 {
			break
		}
		// A short even Qwen window is evaluated sequentially to preserve
		// its convolution history. It cannot amortize a speculative pass.
		if gate != nil && k > 1 && rollback.decoder.sequentialPrefill(k) {
			k = 1
		}
		window := append([]int{lastTok}, guesses[:k-1]...)
		for _, g := range window[1:] {
			if g < 0 || g >= v {
				return nil, stats, fmt.Errorf("nlp/gpu: n-gram guess %d out of vocab %d", g, v)
			}
		}
		var start time.Time
		if gate != nil {
			start = time.Now()
		}
		if err := rollback.save(pos, k); err != nil {
			return nil, stats, err
		}
		var acc []int
		if greedy {
			var err error
			acc, err = verifier.verify(window, pos)
			if err != nil {
				return nil, stats, err
			}
		} else {
			tl, err := target.StepN(window, pos)
			if err != nil {
				return nil, stats, err
			}
			acc = sampling.VerifyLookup(window[1:], func(i int) []float64 {
				return speculativeDist(s, tl[i*v:(i+1)*v])
			}, rng)
		}
		var stopped bool
		var elapsed time.Duration
		if gate != nil {
			elapsed = time.Since(start)
		}
		before := len(out)
		out, stopped = control.Emit(out, acc, maxNew-gen, s)
		emitted := len(out) - before
		accepted := len(acc)
		if stopped {
			accepted = emitted
		}
		if gate != nil && k > 1 {
			start = time.Now()
		}
		if err := rollback.accept(window, pos, k, accepted); err != nil {
			return nil, stats, err
		}
		stats.Proposed += k - 1
		stats.Accepted += min(len(acc)-1, accepted)
		if stopped {
			return out, stats, nil
		}
		if gate != nil {
			if k == 1 {
				gate.observePlain(acc[0], elapsed)
			} else {
				gate.observeDraft(gen+emitted, emitted, elapsed+time.Since(start))
			}
		}
		pos += len(acc)
		lastTok = acc[len(acc)-1]
		gen += emitted
	}
	return out, stats, finish(out)
}
