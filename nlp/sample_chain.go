package nlp

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/internal/simd"
)

// SamplerStage names one step of a sampler chain, spelled as in llama.cpp's
// --samplers list.
type SamplerStage string

// The stages of a [SamplerChain]. Each uses the settings of the same name in
// the chain's [Sampler] and does nothing while those are off.
const (
	StagePenalties   SamplerStage = "penalties"   // RepeatPenalty, FreqPenalty, PresencePenalty
	StageDRY         SamplerStage = "dry"         // DRYMultiplier and the other DRY fields
	StageTopNSigma   SamplerStage = "top_n_sigma" // TopNSigma
	StageTopK        SamplerStage = "top_k"       // TopK
	StageTypical     SamplerStage = "typ_p"       // Typical
	StageTopP        SamplerStage = "top_p"       // TopP
	StageMinP        SamplerStage = "min_p"       // MinP
	StageXTC         SamplerStage = "xtc"         // XTCProbability, XTCThreshold
	StageTemperature SamplerStage = "temperature" // Temperature, DynaTempRange, DynaTempExp
	// StageInfill is for filling a gap in code, after top_k and top_p. It
	// needs [WithInfill].
	StageInfill SamplerStage = "infill"
	// StageAdaptiveP replaces the final draw, wherever it is listed.
	StageAdaptiveP SamplerStage = "adaptive_p"
)

// samplerStages lists every stage in llama.cpp's default order, which leaves
// out infill and adaptive_p, with the letter that --sampler-seq uses.
var samplerStages = []struct {
	stage   SamplerStage
	letter  rune
	aliases []string
}{
	{StagePenalties, 'e', nil},
	{StageDRY, 'd', nil},
	{StageTopNSigma, 's', nil},
	{StageTopK, 'k', nil},
	{StageTypical, 'y', []string{"typ"}},
	{StageTopP, 'p', []string{"nucleus"}},
	{StageMinP, 'm', nil},
	{StageXTC, 'x', nil},
	{StageTemperature, 't', []string{"temp"}},
	{StageInfill, 'i', nil},
	{StageAdaptiveP, 'a', nil},
}

// DefaultSamplerStages returns llama.cpp's default order: penalties, dry,
// top_n_sigma, top_k, typ_p, top_p, min_p, xtc, temperature.
func DefaultSamplerStages() []SamplerStage {
	stages := make([]SamplerStage, 0, len(samplerStages))
	for _, s := range samplerStages {
		if s.stage != StageInfill && s.stage != StageAdaptiveP {
			stages = append(stages, s.stage)
		}
	}
	return stages
}

// ParseSamplerStages reads stage names as llama.cpp does: case does not
// matter, "top-k" and "topk" mean top_k, and nucleus, temp and typ are short
// for top_p, temperature and typ_p. It returns an error for a name that it
// does not know; llama.cpp logs a warning and leaves the stage out.
func ParseSamplerStages(names ...string) ([]SamplerStage, error) {
	stages := make([]SamplerStage, 0, len(names))
next:
	for _, name := range names {
		lower := strings.ToLower(name)
		for _, s := range samplerStages {
			full := string(s.stage)
			if lower == full || lower == strings.ReplaceAll(full, "_", "-") || lower == strings.ReplaceAll(full, "_", "") || slices.Contains(s.aliases, lower) {
				stages = append(stages, s.stage)
				continue next
			}
		}
		return nil, fmt.Errorf("nlp: unknown sampler %q", name)
	}
	return stages, nil
}

// ParseSamplerSequence reads llama.cpp's short form with one letter per
// stage: e penalties, d dry, s top_n_sigma, k top_k, y typ_p, p top_p,
// m min_p, x xtc, t temperature, i infill, a adaptive_p.
func ParseSamplerSequence(sequence string) ([]SamplerStage, error) {
	stages := make([]SamplerStage, 0, len(sequence))
next:
	for _, letter := range sequence {
		for _, s := range samplerStages {
			if letter == s.letter {
				stages = append(stages, s.stage)
				continue next
			}
		}
		return nil, fmt.Errorf("nlp: unknown sampler letter %q", letter)
	}
	return stages, nil
}

// SamplerChain applies the filters of a [Sampler] in an order that the caller
// picks, as llama.cpp's --samplers does. A stage sees only the tokens that the
// earlier stages kept, with probabilities renormalized over them, and a stage
// that is not listed does not run. Without [StageTemperature] the draw uses
// the model's own distribution, even if Temperature is 0.
//
// With [StageAdaptiveP] the final draw prefers tokens whose probability is
// near a target (llama.cpp's adaptive-p). It keeps an average of the
// probabilities it selected and moves the target the other way, which
// pulls the average toward the setting. That state belongs to one sequence: use a
// new chain or [SamplerChain.Reset] for the next one.
type SamplerChain struct {
	// Sampler holds the settings of the stages. Epsilon, Eta and
	// TemperatureLast have no effect here.
	Sampler *Sampler
	// Stages is the order, first to last.
	Stages []SamplerStage

	adaptive         bool
	target, decay    float64
	weighted, weight float64

	text func(id int) string // for StageInfill, nil without WithInfill
	ends []int
	end  int // the most likely of ends before any stage, or -1

	// Scratch: scores by token, then the live tokens and values in their order.
	logits                  []float64
	live                    []int
	values, probs, original []float64
}

var _ TokenSampler = (*SamplerChain)(nil)

// SamplerChainOption configures a [SamplerChain].
type SamplerChainOption func(*SamplerChain)

// WithAdaptiveP sets the target probability and the decay of
// [StageAdaptiveP]. A negative target draws from the distribution as it is,
// which is the default. The average covers about 1/(1-decay) tokens;
// llama.cpp's default decay is 0.9. It panics unless target ≤ 1 and decay is
// in [0, 0.99].
func WithAdaptiveP(target, decay float64) SamplerChainOption {
	if !(target <= 1) || !(decay >= 0 && decay <= 0.99) {
		panic(fmt.Sprintf("nlp: WithAdaptiveP(%v, %v) needs a target of at most 1 and a decay in [0, 0.99]", target, decay))
	}
	return func(c *SamplerChain) { c.target, c.decay = target, decay }
}

// WithInfill configures [StageInfill], llama.cpp's filter for
// fill-in-the-middle prompts. text returns what a token adds to the output,
// and ends are the tokens that end generation.
//
// The stage ends the text early rather than guess: only the end tokens stay if
// three times their probability, multiplied by the number of candidates,
// exceeds that of the others. Otherwise it counts a token together with the
// tokens that its text begins, and drops tokens below 20 % and then those
// below an equal share. If that leaves no text token, it picks the most likely
// end token. If all of those are masked, it keeps the most likely token, where
// llama.cpp would still end.
func WithInfill(text func(id int) string, ends ...int) SamplerChainOption {
	return func(c *SamplerChain) { c.text, c.ends = text, slices.Clone(ends) }
}

// NewSamplerChain returns a sampler that runs s's filters in the given order.
// If a plain [Sampler] draws from the same distribution, it returns that
// instead of a [SamplerChain], because the GPU decoders have faster paths for
// it. s is not changed, but the result shares its random numbers.
func NewSamplerChain(s *Sampler, stages []SamplerStage, opts ...SamplerChainOption) TokenSampler {
	settings := *s
	settings.rng = s.source()
	c := &SamplerChain{Sampler: &settings, Stages: slices.Clone(stages), target: -1, decay: 0.9}
	for _, opt := range opts {
		opt(c)
	}
	c.adaptive = c.target >= 0 && slices.Contains(c.Stages, StageAdaptiveP)
	c.Reset()
	if plain := c.plain(); plain != nil {
		return plain
	}
	return c
}

// Reset clears the average of [StageAdaptiveP] before a new sequence.
func (c *SamplerChain) Reset() {
	c.weight = 1 / (1 - c.decay)
	c.weighted = c.target * c.weight
}

// active reports whether the settings give the stage something to do.
func (c *SamplerChain) active(stage SamplerStage) bool {
	s := c.Sampler
	switch stage {
	case StagePenalties:
		return s.hasTokenPenalties()
	case StageDRY:
		return s.DRYMultiplier > 0
	case StageTopNSigma:
		return s.TopNSigma > 0
	case StageTopK:
		return s.TopK > 0
	case StageTypical:
		return s.Typical > 0 && s.Typical < 1
	case StageTopP:
		return s.TopP > 0 && s.TopP < 1
	case StageMinP:
		return s.MinP > 0
	case StageXTC:
		return s.XTCProbability > 0 && s.XTCThreshold > 0
	case StageTemperature:
		return s.Temperature != 1 || s.DynaTempRange > 0
	case StageInfill:
		return c.text != nil
	}
	return false
}

// plain returns a Sampler that draws like the chain, or nil. It knows two
// orders: llama.cpp's default with any stages left out, and the same with the
// temperature right after the penalties.
func (c *SamplerChain) plain() *Sampler {
	if c.adaptive {
		return nil
	}
	order := DefaultSamplerStages()
	last, tempered, filtered, first := -1, false, false, false
	plain := Sampler{Temperature: 1, TemperatureLast: true, rng: c.Sampler.rng}
	s := c.Sampler
	for _, stage := range c.Stages {
		if !c.active(stage) {
			continue
		}
		if stage == StageTemperature {
			if tempered {
				return nil
			}
			tempered, first = true, !filtered
			plain.Temperature, plain.DynaTempRange, plain.DynaTempExp = s.Temperature, s.DynaTempRange, s.DynaTempExp
			continue
		}
		position := slices.Index(order, stage)
		if position <= last {
			return nil
		}
		last = position
		penalty := stage == StagePenalties || stage == StageDRY
		filtered = filtered || !penalty
		if tempered && (penalty || !first) {
			return nil
		}
		switch stage {
		case StagePenalties:
			plain.RepeatPenalty, plain.FreqPenalty, plain.PresencePenalty, plain.PenaltyLastN = s.RepeatPenalty, s.FreqPenalty, s.PresencePenalty, s.PenaltyLastN
		case StageDRY:
			plain.DRYMultiplier, plain.DRYBase, plain.DRYAllowedLen, plain.DRYRange, plain.DRYBreakers = s.DRYMultiplier, s.DRYBase, s.DRYAllowedLen, s.DRYRange, s.DRYBreakers
		case StageTopNSigma:
			plain.TopNSigma = s.TopNSigma
		case StageTopK:
			plain.TopK = s.TopK
		case StageTypical:
			plain.Typical = s.Typical
		case StageTopP:
			plain.TopP = s.TopP
		case StageMinP:
			plain.MinP = s.MinP
		case StageXTC:
			plain.XTCProbability, plain.XTCThreshold = s.XTCProbability, s.XTCThreshold
		}
	}
	if tempered && first && filtered && plain.Temperature > 0 {
		// Sampler scales first, but runs min-p before typical then.
		if plain.DynaTempRange > 0 || plain.Typical > 0 {
			return nil
		}
		plain.TemperatureLast = false
	}
	if plain.Temperature <= 0 && (plain.DynaTempRange > 0 || !first && (plain.Typical > 0 || plain.XTCProbability > 0)) {
		// A greedy Sampler ignores its filters. These two can drop the most
		// likely token before the temperature sees it.
		return nil
	}
	return &plain
}

// Sample draws a token without history, so the penalties and DRY do nothing.
func (c *SamplerChain) Sample(logits []float64) int { return c.SampleWithHistory(logits, nil) }

// SampleWithHistory runs the stages and draws a token. history is the prompt
// and the tokens generated so far.
func (c *SamplerChain) SampleWithHistory(logits []float64, history []int) int {
	probs := c.filter(logits, history)
	if len(probs) == 0 {
		return sampling.Argmax(logits)
	}
	if c.adaptive {
		return c.drawAdaptive(probs)
	}
	return c.live[sampling.Categorical(probs, c.Sampler.DrawUniform())]
}

// filter runs the stages and returns the probabilities of the live tokens. It
// returns none if no token has a score.
func (c *SamplerChain) filter(logits []float64, history []int) []float64 {
	c.logits = append(c.logits[:0], logits...)
	c.live = c.live[:0]
	for i, v := range logits {
		if v > math.Inf(-1) {
			c.live = append(c.live, i)
		}
	}
	if len(c.live) == 0 {
		return nil
	}
	c.end = -1
	for _, id := range c.ends {
		if id >= 0 && id < len(logits) && logits[id] > math.Inf(-1) && (c.end < 0 || logits[id] > logits[c.end]) {
			c.end = id
		}
	}
	for _, stage := range c.Stages {
		if c.active(stage) {
			c.apply(stage, history)
		}
	}
	return c.softmax()
}

// drawAdaptive is llama.cpp's adaptive-p: quadratic near the target, linear in
// the tails, over the probabilities that the other stages left.
func (c *SamplerChain) drawAdaptive(probs []float64) int {
	const width, peak, sharpness = 0.3, 5, 10
	target := min(max(2*c.target-c.weighted/c.weight, 0), 1)
	for i, id := range c.live {
		d := math.Abs(probs[i]-target) / width
		c.logits[id] = peak - sharpness*d*d/(1+d)
	}
	c.original = append(c.original[:0], probs...)
	i := sampling.Categorical(c.softmax(), c.Sampler.DrawUniform())
	c.weighted = c.original[i] + c.decay*c.weighted
	c.weight = 1 + c.decay*c.weight
	return c.live[i]
}

// gather copies the scores of the live tokens.
func (c *SamplerChain) gather() []float64 {
	c.values = c.values[:0]
	for _, id := range c.live {
		c.values = append(c.values, c.logits[id])
	}
	return c.values
}

// softmax returns the probabilities of the live tokens, in their order.
func (c *SamplerChain) softmax() []float64 {
	values := c.gather()
	c.probs = slices.Grow(c.probs[:0], len(values))[:len(values)]
	inv := 1 / simd.ExpSumF64(c.probs, values, slices.Max(values))
	for i := range c.probs {
		c.probs[i] *= inv
	}
	return c.probs
}

// keep drops every live token i for which ok(i) is false.
func (c *SamplerChain) keep(ok func(i int) bool) {
	kept := c.live[:0]
	for i, id := range c.live {
		if ok(i) {
			kept = append(kept, id)
		} else {
			c.logits[id] = math.Inf(-1)
		}
	}
	c.live = kept
}

func (c *SamplerChain) apply(stage SamplerStage, history []int) {
	s := c.Sampler
	switch stage {
	case StagePenalties:
		if s.PenaltyLastN > 0 && len(history) > s.PenaltyLastN {
			history = history[len(history)-s.PenaltyLastN:]
		}
		if len(history) > 0 {
			ApplyPenalties(c.logits, history, s.RepeatPenalty, s.FreqPenalty, s.PresencePenalty)
		}
	case StageDRY:
		s.applyDRY(c.logits, history)
	case StageTopNSigma:
		values := c.gather()
		topNSigmaMask(values, s.TopNSigma)
		c.keep(func(i int) bool { return values[i] > math.Inf(-1) })
	case StageTopK:
		if s.TopK < len(c.live) {
			cut := kthLargest(c.gather(), s.TopK)
			c.keep(func(i int) bool { return c.logits[c.live[i]] >= cut })
		}
	case StageTypical:
		probs := c.softmax()
		typicalTruncate(probs, s.Typical)
		c.keep(func(i int) bool { return probs[i] > 0 })
	case StageTopP:
		probs := c.softmax()
		nucleusTopP(probs, s.TopP)
		c.keep(func(i int) bool { return probs[i] > 0 })
	case StageMinP:
		values := c.gather()
		top := slices.Max(values)
		cut := min(top+math.Log(s.MinP), top)
		c.keep(func(i int) bool { return values[i] >= cut })
	case StageXTC:
		c.original = append(c.original[:0], c.softmax()...)
		s.applyXTC(c.probs)
		c.keep(func(i int) bool { return c.original[i] < s.XTCThreshold || c.probs[i] > 0 })
	case StageTemperature:
		c.temper()
	case StageInfill:
		c.infill()
	}
}

// infill is described at [WithInfill].
func (c *SamplerChain) infill() {
	probs := c.softmax()
	top := sampling.Argmax(probs)
	isEnd := func(i int) bool { return slices.Contains(c.ends, c.live[i]) }
	var ending, text float64
	for i, p := range probs {
		if isEnd(i) {
			ending += p
		} else {
			text += p
		}
	}
	if 3*ending*float64(len(probs)) > text {
		c.keep(isEnd)
		return
	}
	c.mergePrefixes(probs)
	// Two passes: a fixed threshold, then an equal share of what is left.
	threshold, scale, count := 0.2, 1.0, 0
	for range 2 {
		var sum float64
		count = 0
		for i, p := range probs {
			switch {
			case isEnd(i):
				sum += p
			case p/scale >= threshold:
				sum += p
				count++
			default:
				probs[i] = 0
			}
		}
		threshold, scale = 1/float64(count+1), sum
		if count == 0 {
			break
		}
	}
	switch {
	case count > 0:
		c.keep(func(i int) bool { return isEnd(i) || probs[i] > 0 })
	case c.end >= 0:
		c.keep(func(int) bool { return false })
		c.live = append(c.live, c.end)
		c.logits[c.end] = 0
	default:
		c.keep(func(i int) bool { return i == top })
	}
}

// mergePrefixes adds up the probabilities of live tokens of which one's text
// begins the other's. The more likely token of a pair gets the sum and the
// other gets zero. Pairs are visited from the most likely token on, as in
// llama.cpp. Sorting by text finds them without comparing all tokens.
func (c *SamplerChain) mergePrefixes(probs []float64) {
	type candidate struct {
		text string
		rank int
	}
	order := make([]int, len(probs)) // by falling probability
	for i := range order {
		order[i] = i
	}
	slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(probs[b], probs[a]) })
	sorted := make([]candidate, len(order))
	texts := make([]string, len(order)) // by rank
	for rank, i := range order {
		texts[rank] = c.text(c.live[i])
		sorted[rank] = candidate{texts[rank], rank}
	}
	slices.SortFunc(sorted, func(a, b candidate) int {
		return cmp.Or(strings.Compare(a.text, b.text), cmp.Compare(a.rank, b.rank))
	})
	var longer []int
	for rank, text := range texts {
		i := order[rank]
		if text == "" || probs[i] == 0 {
			continue
		}
		first, _ := slices.BinarySearchFunc(sorted, text, func(a candidate, text string) int { return strings.Compare(a.text, text) })
		longer = longer[:0]
		for _, other := range sorted[first:] {
			if !strings.HasPrefix(other.text, text) {
				break
			}
			if j := order[other.rank]; j != i && probs[j] > 0 {
				longer = append(longer, other.rank)
			}
		}
		slices.Sort(longer)
		for _, other := range longer {
			j := order[other]
			if probs[j] > probs[i] {
				probs[j] += probs[i]
				probs[i] = 0
				break
			}
			probs[i] += probs[j]
			probs[j] = 0
		}
	}
}

// temper scales the live scores. The dynamic temperature normalizes by the
// number of live tokens. llama.cpp also counts those that top_n_sigma masked,
// so the two differ if both filters are on.
func (c *SamplerChain) temper() {
	s := c.Sampler
	t := s.Temperature
	if s.DynaTempRange > 0 {
		var h float64
		for _, p := range c.softmax() {
			if p > 0 {
				h -= p * math.Log(p)
			}
		}
		t = s.temperatureFromEntropy(h, len(c.live))
	}
	if !(t > 0) {
		top := sampling.Argmax(c.gather())
		c.keep(func(i int) bool { return i == top })
		return
	}
	for _, id := range c.live {
		c.logits[id] /= t
	}
}
