package gpu

import (
	"fmt"
	"math/rand/v2"

	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/nlp"
)

// Stepper is the decode surface SpeculativeGenerate drives — both [Decoder] (Llama-style) and
// [GPTDecoder] implement it, so target and draft may be either architecture (same tokenizer/vocab).
type Stepper interface {
	Step(token, pos int) ([]float32, error)
	StepN(tokens []int, pos int) ([]float32, error)
	StepNLast(tokens []int, pos int) ([]float32, error)
	Vocab() int
	Ctx() int
}

func prefillSpeculativeCache(d Stepper, tokens []int) error {
	if cached, ok := d.(interface{ prefillCache([]int) error }); ok {
		return cached.prefillCache(tokens)
	}
	_, err := d.StepNLast(tokens, 0)
	return err
}

// SpeculativeGenerate decodes with speculative sampling (Leviathan et al. 2023, §R53) on the
// batched decoders (§T419/§T424): a small draft proposes lookahead-1 tokens autoregressively
// (Step each), the target verifies the whole window in ONE batched StepN, and
// nlp.SpeculativeRun's accept/reject keeps the output distributed EXACTLY as the target — with a
// greedy sampler the token sequence equals the target's plain Generate token-for-token, at fewer
// target steps. The next window overwrites rejected KV rows. Both steppers
// must share the tokenizer/vocab; seed drives
// the accept/reject RNG. Returns prompt+generated ids and the proposal/acceptance stats.
// Qwen3.5 restores rejected windows from a checkpoint and replays the accepted prefix.
// History-dependent penalties on a Qwen3.5 target use ordinary generation.
// [nlp.WithEOS] and [nlp.WithTokenCallback] observe only emitted tokens.
func SpeculativeGenerate(target, draft Stepper, prompt []int, maxNew, lookahead int, s *nlp.Sampler, seed uint64, opts ...nlp.GenerateOption) ([]int, nlp.SpecStats, error) {
	var stats nlp.SpecStats
	if target.Vocab() != draft.Vocab() {
		return nil, stats, fmt.Errorf("nlp/gpu: speculative vocab mismatch: target %d vs draft %d", target.Vocab(), draft.Vocab())
	}
	if len(prompt) == 0 {
		return nil, stats, fmt.Errorf("nlp/gpu: SpeculativeGenerate needs a non-empty prompt")
	}
	if d, ok := target.(*Decoder); ok && d.qwen35 != nil && samplerUsesHistory(s) {
		out, err := d.Generate(prompt, maxNew, s, opts...)
		return out, stats, err
	}
	targetRollback, err := newSpeculativeRollback(target)
	if err != nil {
		return nil, stats, err
	}
	defer targetRollback.release()
	draftRollback, err := newSpeculativeRollback(draft)
	if err != nil {
		return nil, stats, err
	}
	defer draftRollback.release()
	if targetDecoder, ok := target.(*Decoder); ok {
		if draftDecoder, ok := draft.(*Decoder); ok && draftDecoder == targetDecoder {
			return nil, stats, fmt.Errorf("nlp/gpu: speculative target and draft require separate decoders")
		}
	}
	if lookahead < 2 {
		lookahead = 4
	}
	rng := rand.New(rand.NewPCG(seed, 0x9e3779b9))
	out, err := beginSpeculativeTarget(target, prompt, maxNew, s, rng)
	if err != nil {
		return nil, stats, err
	}
	gen := len(out) - len(prompt)
	control := generation.Resolve(opts)
	if (gen > 0 && control.Stop(out[len(prompt)], s)) || gen >= maxNew || (targetRollback.decoder != nil && gen == 0) {
		return out, stats, nil
	}
	// Both caches end just before the first window's lead token.
	pos := len(out) - 1
	if pos > 0 {
		if err := prefillSpeculativeCache(draft, prompt[:pos]); err != nil {
			return nil, stats, err
		}
	}
	lastTok := out[pos]
	// The last proposal only needs a cache entry. Built-in decoders can
	// write it without projecting or downloading logits.
	stepDraftCache := func(token, pos int) error {
		_, err := draft.Step(token, pos)
		return err
	}
	if d, ok := draft.(interface{ stepCache(token, pos int) error }); ok {
		stepDraftCache = d.stepCache
	}
	greedy := s.Temperature <= 0
	verifier := newGreedyVerifier(target)
	var greedyDraft greedyTokenStepper
	if greedy && !deviceTopKSamplingDisabled() {
		greedyDraft, _ = draft.(greedyTokenStepper)
	}

	for gen < maxNew {
		k := lookahead
		if greedy {
			k = min(k, maxNew-gen)
		}
		if pos+k > target.Ctx() {
			k = target.Ctx() - pos
		}
		if pos+k > draft.Ctx() { // the draft writes KV rows through pos+k-1 too
			k = draft.Ctx() - pos
		}
		if k < 1 {
			break
		}
		if err := draftRollback.save(pos, k-1); err != nil {
			return nil, stats, err
		}
		// 1. Draft proposes k-1 tokens autoregressively starting from lastTok and
		//    captures the proposal distributions for stochastic verification.
		window := make([]int, 1, k)
		window[0] = lastTok
		var qs [][]float64
		if !greedy {
			qs = make([][]float64, 0, k-1)
		}
		for i := 0; i < k-1; i++ {
			if greedyDraft != nil {
				token, used, err := greedyDraft.stepGreedyToken(window[i], pos+i)
				if err != nil {
					return nil, stats, err
				}
				if used {
					window = append(window, token)
					continue
				}
			}
			lg, err := draft.Step(window[i], pos+i)
			if err != nil {
				return nil, stats, err
			}
			if greedy {
				window = append(window, sampling.Argmax(lg))
				continue
			}
			q := speculativeDist(s, lg)
			qs = append(qs, q)
			window = append(window, sampleFrom(q, rng))
		}
		// 2. target verifies the whole window in ONE batched step: row i = target logits after
		//    window[..i], i.e. the k conditional distributions p_0..p_{k-1} SpeculativeRun needs.
		if err := targetRollback.save(pos, k); err != nil {
			return nil, stats, err
		}
		var acc []int
		var err error
		if greedy {
			acc, err = verifier.verify(window, pos)
		} else {
			var logits []float32
			logits, err = target.StepN(window, pos)
			if err == nil {
				acc = verifyWindow(s, logits, target.Vocab(), qs, window[1:], rng)
			}
		}
		if err != nil {
			return nil, stats, err
		}
		var stopped bool
		before := len(out)
		out, stopped = control.Emit(out, acc, maxNew-gen, s)
		emitted := len(out) - before
		accepted := len(acc)
		if stopped {
			accepted = emitted
		}
		if err := targetRollback.accept(window, pos, k, accepted); err != nil {
			return nil, stats, err
		}
		if err := draftRollback.accept(window, pos, k-1, accepted); err != nil {
			return nil, stats, err
		}
		stats.Proposed += k - 1
		stats.Accepted += min(len(acc)-1, accepted)
		if stopped {
			break
		}
		// Only a full acceptance can need the last proposal in the draft cache.
		// A greedy call that reaches its token limit has no next window to seed.
		if len(acc) == k && (!greedy || gen+k < maxNew) {
			if err := stepDraftCache(window[k-1], pos+k-1); err != nil {
				return nil, stats, err
			}
		}
		// window KVs sit at pos..pos+k-1; verified = lastTok + the accepted drafts.
		pos += len(acc) // 1 (lastTok) + (len(acc)-1) accepted draft tokens
		lastTok = acc[len(acc)-1]
		gen += emitted
	}
	return out, stats, nil
}

func verifyWindow(s *nlp.Sampler, logits []float32, vocab int, draft [][]float64, guesses []int, rng *rand.Rand) []int {
	if s.Temperature <= 0 {
		return verifyGreedyWindow(logits, vocab, guesses)
	}
	accepted := make([]int, 0, len(guesses)+1)
	for i, guess := range guesses {
		p := speculativeDist(s, logits[i*vocab:(i+1)*vocab])
		token, ok := nlp.SpeculativeSample(p, draft[i], guess, rng)
		accepted = append(accepted, token)
		if !ok {
			return accepted
		}
	}
	start := len(guesses) * vocab
	bonus := speculativeDist(s, logits[start:start+vocab])
	return append(accepted, sampling.Draw(bonus, rng))
}

// A greedy draft and target both assign all probability to one token. The
// first mismatch emits the target token, and a full match earns one bonus.
func verifyGreedyWindow(logits []float32, vocab int, guesses []int) []int {
	accepted := make([]int, 0, len(guesses)+1)
	for i := range len(guesses) + 1 {
		token := sampling.Argmax(logits[i*vocab : (i+1)*vocab])
		accepted = append(accepted, token)
		if i < len(guesses) && token != guesses[i] {
			break
		}
	}
	return accepted
}

func speculativeDist(s *nlp.Sampler, logits []float32) []float64 {
	values := make([]float64, len(logits))
	for i, x := range logits {
		values[i] = float64(x)
	}
	return s.Dist(values)
}

// sampleFrom draws an index from a probability distribution.
func sampleFrom(p []float64, rng *rand.Rand) int {
	u := rng.Float64()
	var cum float64
	for i, q := range p {
		cum += q
		if u <= cum {
			return i
		}
	}
	return len(p) - 1
}
