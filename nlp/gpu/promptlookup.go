package gpu

import (
	"fmt"
	"math/rand/v2"

	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/nlp"
)

// PromptLookupGenerate decodes with prompt-lookup (n-gram) speculative decoding (Yang et al. 2023
// LLMA / Saxena, §R89) on a batched decoder (§T426): NO draft model — each round the candidate
// continuation is copied from the running sequence's own history (nlp.NgramLookup), the target
// verifies the whole window in ONE batched StepN, and the accept/reject rule keeps the output
// distributed EXACTLY as the target (token-for-token identical to plain Generate under greedy
// sampling). The speedup comes from tasks whose output repeats the input — summarization, RAG,
// code editing. When no n-gram recurs, rounds degrade to plain single-token steps. maxNgram≤0
// defaults to 3, draftLen≤0 to 10. Returns prompt+generated ids and the accept stats.
// Qwen3.5 checkpoints its recurrent state for each speculative window.
// History-dependent penalties on Qwen3.5 use ordinary generation.
// [nlp.WithEOS] and [nlp.WithTokenCallback] observe only emitted tokens.
func PromptLookupGenerate(target Stepper, prompt []int, maxNew, maxNgram, draftLen int, s *nlp.Sampler, seed uint64, opts ...nlp.GenerateOption) ([]int, nlp.SpecStats, error) {
	var stats nlp.SpecStats
	if len(prompt) == 0 {
		return nil, stats, fmt.Errorf("nlp/gpu: PromptLookupGenerate needs a non-empty prompt")
	}
	if d, ok := target.(*Decoder); ok && d.qwen35 != nil && samplerUsesHistory(s) {
		out, err := d.Generate(prompt, maxNew, s, opts...)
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
	control := generation.Resolve(opts)
	if (gen > 0 && control.Stop(out[len(prompt)], s)) || gen >= maxNew || (rollback.decoder != nil && gen == 0) {
		return out, stats, nil
	}
	v := target.Vocab()

	pos := len(out) - 1
	lastTok := out[pos]
	verifier := newGreedyVerifier(target)
	greedy := s.Temperature <= 0

	for gen < maxNew {
		// guesses copied from the sequence's own history; the guessed continuation follows lastTok,
		// so the lookup runs on out (which ends with lastTok).
		limit := draftLen
		if greedy {
			limit = min(limit, maxNew-gen-1)
		}
		var guesses []int
		if limit > 0 {
			guesses = nlp.NgramLookup(out, maxNgram, limit)
		}
		k := 1 + len(guesses)
		if pos+k > target.Ctx() {
			k = target.Ctx() - pos
		}
		if k < 1 {
			break
		}
		window := append([]int{lastTok}, guesses[:k-1]...)
		for _, g := range window[1:] {
			if g < 0 || g >= v {
				return nil, stats, fmt.Errorf("nlp/gpu: n-gram guess %d out of vocab %d", g, v)
			}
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
		before := len(out)
		out, stopped = control.Emit(out, acc, maxNew-gen, s)
		emitted := len(out) - before
		accepted := len(acc)
		if stopped {
			accepted = emitted
		}
		if err := rollback.accept(window, pos, k, accepted); err != nil {
			return nil, stats, err
		}
		stats.Proposed += k - 1
		stats.Accepted += min(len(acc)-1, accepted)
		if stopped {
			break
		}
		pos += len(acc)
		lastTok = acc[len(acc)-1]
		gen += emitted
	}
	return out, stats, nil
}
