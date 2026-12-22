package gpu

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

// StepHidden advances the decoder by one token like Step and ADDITIONALLY returns the
// final hidden state [dim] (the residual stream after the final LayerNorm — the row the
// LM head projects, still resident in the decoder's scratch after the step). This is
// the attachment point for auxiliary decoding heads (§T446, Medusa): the hidden row
// costs one extra small download, no extra GPU work.
func (d *GPTDecoder) StepHidden(token, pos int) (logits, hidden []float32, err error) {
	logits, err = d.Step(token, pos)
	if err != nil {
		return nil, nil, err
	}
	hidden = make([]float32, d.d)
	if err := d.residentScratch().xn.DownloadF32(hidden); err != nil {
		return nil, nil, err
	}
	return logits, hidden, nil
}

// StepNHidden advances the decoder by k tokens like StepN and ADDITIONALLY returns
// the k final hidden rows [k·dim] (§T455): the rows are still resident in the
// decoder's scratch after the step, so the extra cost is one small download. This is
// what lets Medusa draft the NEXT window from the current verify pass — one batched
// step per round instead of two.
func (d *GPTDecoder) StepNHidden(tokens []int, pos int) (logits, hidden []float32, err error) {
	logits, err = d.StepN(tokens, pos)
	if err != nil {
		return nil, nil, err
	}
	s, err := d.scratchForRows(len(tokens))
	if err != nil {
		return nil, nil, err
	}
	hidden = make([]float32, len(tokens)*d.d)
	if err := s.xn.DownloadF32(hidden); err != nil {
		return nil, nil, err
	}
	return logits, hidden, nil
}

// StepHidden is the Llama decoder's sibling (§T447): Step plus the final RMSNorm'd
// hidden row still resident in the decoder's scratch.
func (d *Decoder) StepHidden(token, pos int) (logits, hidden []float32, err error) {
	if d.eager != nil {
		return nil, nil, fmt.Errorf("nlp/gpu: hidden rows are unavailable for the eager decoder")
	}
	logits, err = d.Step(token, pos)
	if err != nil {
		return nil, nil, err
	}
	hidden = make([]float32, d.d)
	if err := d.xn.b.DownloadF32(hidden); err != nil {
		return nil, nil, err
	}
	return logits, hidden, nil
}

// StepNHidden is the Llama decoder's sibling of GPTDecoder.StepNHidden (§T455).
func (d *Decoder) StepNHidden(tokens []int, pos int) (logits, hidden []float32, err error) {
	if d.eager != nil {
		return nil, nil, fmt.Errorf("nlp/gpu: hidden rows are unavailable for the eager decoder")
	}
	if err := d.validatePrefill(tokens, pos); err != nil {
		return nil, nil, err
	}
	logits = make([]float32, len(tokens)*d.v)
	hidden = make([]float32, len(tokens)*d.d)
	// Each physical pass reuses the same scratch. Download its normalized
	// rows before the next pass writes them. Recurrent decoders step one
	// token at a time in their resident row.
	for first := 0; first < len(tokens); {
		rows := d.prefillChunkRows(pos+first, len(tokens)-first)
		if d.hasUncheckpointedRecurrentState() {
			rows = 1
		}
		end := first + rows
		if err := d.runPrefillChunk(tokens[first:end], pos+first, false, false, prefillResult{logits: logits[first*d.v : end*d.v]}); err != nil {
			return nil, nil, err
		}
		scratch, err := d.scratchForRows(rows)
		if err != nil {
			return nil, nil, err
		}
		if err := scratch.xn.b.DownloadF32(hidden[first*d.d : end*d.d]); err != nil {
			return nil, nil, err
		}
		first = end
	}
	return logits, hidden, nil
}

// HiddenStepper is a Stepper that can also expose the final hidden state(s) of a
// step — the hook auxiliary decoding heads need. Both batched decoders ([Decoder]
// and [GPTDecoder], Metal or Vulkan) satisfy it.
type HiddenStepper interface {
	Stepper
	StepHidden(token, pos int) (logits, hidden []float32, err error)
	StepNHidden(tokens []int, pos int) (logits, hidden []float32, err error)
}

var (
	_ HiddenStepper = (*Decoder)(nil)
	_ HiddenStepper = (*GPTDecoder)(nil)
)

// MedusaGenerate decodes with Medusa chain drafting on a batched decoder (§T446/§T447/
// §T455, the GPU sibling of nlp.MedusaGenerate; works for both the Llama and the GPT
// decoder via HiddenStepper). It uses the §T419 lastTok-lead-window convention so a
// round is ONE batched StepNHidden: the window [lastTok, x̂₂…x̂_{K+1}] is verified in a
// single step whose logits accept the longest nlp.TypicalAcceptance(ε,δ)-prefix and
// supply the greedy bonus token, while its HIDDEN rows let the K heads draft the NEXT
// window's proposals host-side ([dim,vocab] projections, negligible). KV rollback is
// free — the position-addressed cache overwrites rejected rows on the next round.
// Compared to draft-model speculative decoding the drafting cost is ~zero (the §T434
// lesson: the draft's own steps ate the win on dispatch-bound decoders); a round costs
// ~1 step for up to K+1 tokens. ε/δ ≤ 0 select the reference defaults. Greedy-anchored,
// not distribution-exact (typical acceptance). Heads must be trained for THIS base
// model (nlp.MedusaHeads on its rollouts/corpus, against its ForwardHidden) and match
// its dim/vocab. [nlp.WithEOS] and [nlp.WithTokenCallback] observe emitted tokens.
func MedusaGenerate(dec HiddenStepper, heads *nlp.MedusaHeads, prompt []int, maxNew int, epsilon, delta float64, opts ...nlp.GenerateOption) ([]int, nlp.SpecStats, error) {
	var stats nlp.SpecStats
	if len(prompt) == 0 {
		return nil, stats, fmt.Errorf("nlp/gpu: MedusaGenerate needs a non-empty prompt")
	}
	if heads == nil || len(heads.W) == 0 {
		return nil, stats, fmt.Errorf("nlp/gpu: MedusaGenerate needs ≥1 Medusa head")
	}
	for k, w := range heads.W {
		if w.Ndim() != 2 || w.Shape()[1] != dec.Vocab() {
			return nil, stats, fmt.Errorf("nlp/gpu: Medusa head %d shape %v != [dim,%d]", k, w.Shape(), dec.Vocab())
		}
		if w.Dtype() != tensor.F32 {
			return nil, stats, fmt.Errorf("nlp/gpu: Medusa head %d dtype %v, want F32 (the decoder is f32)", k, w.Dtype())
		}
	}
	if epsilon <= 0 {
		epsilon = nlp.MedusaEpsilon
	}
	if delta <= 0 {
		delta = nlp.MedusaDelta
	}
	out := append([]int(nil), prompt...)
	control := generation.Resolve(opts)
	pos := 0
	if len(prompt) > 1 { // prefill all but the last token in one batched step (KV-seeding, logits discarded)
		if _, err := dec.StepNLast(prompt[:len(prompt)-1], 0); err != nil {
			return nil, stats, err
		}
		pos = len(prompt) - 1
	}
	lastTok := prompt[len(prompt)-1]
	dim := heads.W[0].Shape()[0]
	v := dec.Vocab()
	gen := 0
	var proposals []int // drafted by the heads from the PREVIOUS round's hidden rows
	for gen < maxNew && pos < dec.Ctx() {
		// window = lead token + proposals, clamped to context and budget (each round emits
		// at most len(window) tokens: the accepted proposals + the greedy bonus).
		if room := min(maxNew-gen, dec.Ctx()-pos) - 1; len(proposals) > room {
			if room < 0 {
				room = 0
			}
			proposals = proposals[:room]
		}
		window := append([]int{lastTok}, proposals...)
		vlog, vhid, err := dec.StepNHidden(window, pos)
		if err != nil {
			return nil, stats, err
		}
		if len(vhid) != len(window)*dim {
			return nil, stats, fmt.Errorf("nlp/gpu: Medusa heads dim %d != decoder hidden %d", dim, len(vhid)/len(window))
		}
		// accept the longest typical prefix of the proposals; row j-1 is the base's
		// distribution after window[..j-1], scoring proposal window[j].
		m := 0
		stats.Proposed += len(window) - 1
		for j := 1; j < len(window); j++ {
			probs := softmaxF64(vlog[(j-1)*v : j*v])
			if !nlp.TypicalAcceptance(probs, window[j], epsilon, delta) {
				break
			}
			m++
		}
		// greedy bonus after the last verified position, then draft the next round's
		// proposals from that position's hidden row (head k predicts offset +2+k, i.e.
		// the tokens FOLLOWING the bonus — the §T419 lead convention keeps this exact).
		bonus := sampling.Argmax(vlog[m*v : (m+1)*v])
		emit := append(append([]int(nil), window[1:1+m]...), bonus)
		var stopped bool
		before := len(out)
		out, stopped = control.Emit(out, emit, maxNew-gen, nil)
		emitted := len(out) - before
		stats.Accepted += min(m, emitted)
		if stopped {
			break
		}
		gen += emitted
		h := vhid[m*dim : (m+1)*dim]
		proposals = proposals[:0]
		for _, w := range heads.W {
			proposals = append(proposals, headArgmax(h, w))
		}
		pos += m + 1
		lastTok = bonus
	}
	return out, stats, nil
}

// headArgmax computes argmax_v hidden·W[:,v] host-side — one [dim,vocab] projection.
func headArgmax(hidden []float32, w *tensor.Tensor) int {
	wd := w.Storage().F32()
	dim, vocab := w.Shape()[0], w.Shape()[1]
	// Accumulate across the vocabulary in ROW order. Written the other way round — a scalar sum per
	// column — every step of the inner loop jumps a whole row to use four bytes, so a [dim,vocab]
	// weight pulls one cache line per element; here each row is one contiguous streaming pass and
	// the accumulator vector is reused.
	//
	// BIT-IDENTICAL: acc[v] sums the same dim products in the same ascending-i order the scalar did,
	// starting from the same +0.0. The argmax still scans v ascending keeping the FIRST strict
	// maximum, so ties break identically.
	acc := make([]float32, vocab)
	for i := range dim {
		hi, row := hidden[i], wd[i*vocab:(i+1)*vocab]
		for v, wv := range row {
			//perfscan:ignore PS3017,PS3075 BCE on scalar single-FMA accumulate; negligible (scalar-dot does not amortize) | same register-block jam as PS
			acc[v] += hi * wv
		}
	}
	best, bestV := 0, float32(math.Inf(-1))
	for v, s := range acc {
		if s > bestV {
			best, bestV = v, s
		}
	}
	return best
}

// softmaxF64 converts one f32 logit row to a stable f64 probability distribution.
//
//perfscan:ignore PS3033 resource-only alloc; returned buffer outlives call (caller keeps)
func softmaxF64(logits []float32) []float64 {
	mx := math.Inf(-1)
	for _, v := range logits {
		if float64(v) > mx {
			mx = float64(v)
		}
	}
	var sum float64
	p := make([]float64, len(logits))
	//perfscan:ignore PS3010 sum fused with dominant per-element math.Exp; add-latency hidden behind exp
	for i, v := range logits {
		p[i] = math.Exp(float64(v) - mx)
		sum += p[i]
	}
	for i := range p {
		p[i] /= sum
	}
	return p
}
