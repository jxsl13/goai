package gpu

import (
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/nlp"
)

// BatchRequest configures one sequence in [GenerateBatch]. A nil Sampler
// selects the decoder's greedy sampling.
type BatchRequest struct {
	// Prompt seeds the sequence.
	Prompt []int
	// MaxNew limits the number of generated tokens.
	MaxNew int
	// Sampler selects a token from the next-token logits.
	Sampler nlp.TokenSampler
	// LogitBias adds per-token scores before history penalties and sampling.
	// A negative infinite score masks a token.
	// IDs outside the model vocabulary are ignored.
	LogitBias map[int]float32
	// CachePrompt overrides the scheduler's default prefix reuse for this request.
	CachePrompt *bool
	// SharedPrefix counts the prompt tokens that later requests are likely to
	// start with, such as a system prompt and tool declarations. For models
	// that resume prompts from recurrent checkpoints, BatchScheduler keeps
	// the last periodic checkpoint within it longer than others. A lone
	// prompt can also retain its first full chunk when it fits inside
	// a shorter shared prefix. This hint changes no output. Other decoders
	// ignore it.
	SharedPrefix int
	// Priority orders waiting requests when admission is constrained. Larger values go first.
	// Ageing bounds how many times a later request can pass an older one.
	Priority int
	// ExpectedOutputTokens is an optional reply-length estimate for breaking ties
	// between equally ranked waiting requests. It is capped at the generation
	// limit, which is also the default when the estimate is zero.
	ExpectedOutputTokens int
	// Options specify per-sequence stopping and streaming.
	Options []nlp.GenerateOption
	// Logprobs requests the chosen token's log probability and this many
	// top candidates (0 through 20). Only BatchScheduler reports scores.
	Logprobs *int
	// DisableSpeculation opts out of prompt lookup in a speculative scheduler.
	DisableSpeculation bool
	// LookupText returns text the output may copy although the prompt spells it
	// differently, such as a file the prompt shows with line numbers. Prompt
	// lookup also drafts from it. It never changes the output. Submit calls it
	// once if the request can use prompt lookup; other decoders and fixed
	// n-gram modes ignore it.
	LookupText func() []int
	// LoRA sets one scale per adapter the decoder loaded (WithMetalLoRA), in
	// load order. Nil uses the decoder's default scales; decoders without
	// adapters reject a non-nil LoRA.
	LoRA []float32
	// ContextShift, when present, lets a BatchScheduler request generate
	// past the context: MaxNew is then not capped by it. Other decoders
	// ignore it.
	ContextShift *ContextShift
	// Media inserts projected images or audio clips into the prompt, in order
	// of their positions. BatchScheduler accepts it on Metal for Qwen3.5 images
	// with shared KV and for decoders whose media rows count as text positions,
	// such as Qwen3-ASR. The prompt must end with text. Such requests are not
	// drafted for and cannot shift their context. Prompt reuse works as for
	// text: equal rows at equal positions share their KV. Other decoders and
	// GenerateBatch reject it.
	Media []PromptMedia
}

// ContextShift drops old tokens when a request fills its context, as
// llama-server's --context-shift: the first Keep tokens stay, the next
// Discard tokens go and the rest moves up. llama-server rotates the cached
// keys of the moved tokens; the scheduler recomputes the moved tokens
// using the retained prefix. Recurrent models without a matching checkpoint
// rebuild the shortened history.
type ContextShift struct {
	// Keep counts the tokens at the start that are never dropped, at most
	// the context minus 4.
	Keep int
	// Discard counts the tokens dropped per shift. Zero drops half of the
	// tokens after Keep.
	Discard int
}

// GenerateBatch generates from independent prompts in one decoder. It returns
// prompt plus generated tokens in request order. Per-request EOS and callbacks
// remove finished sequences from the batch. Decoders with batched prefill
// ingest prompt prefixes before stepping their final tokens. The decoder
// needs one available sequence slot per request that generates tokens.
func GenerateBatch(dec gpudecode.BatchedLlama, requests []BatchRequest) ([][]int, error) {
	type state struct {
		pos, end int
		seq      gpudecode.BatchSequence
		control  generation.Config
	}
	out := make([][]int, len(requests))
	states := make([]state, len(requests))
	active := make([]int, 0, len(requests))
	defer func() {
		for _, st := range states {
			if st.seq != nil {
				st.seq.Release()
			}
		}
	}()
	ctx := dec.Ctx()
	for i, req := range requests {
		if req.CachePrompt != nil && *req.CachePrompt {
			return nil, fmt.Errorf("nlp/gpu: batch request %d uses prompt caching without a scheduler", i)
		}
		if req.Logprobs != nil {
			return nil, fmt.Errorf("nlp/gpu: batch request %d uses logprobs without a scheduler", i)
		}
		if len(req.Media) != 0 {
			return nil, fmt.Errorf("nlp/gpu: batch request %d uses media without a scheduler", i)
		}
		if err := validateBatchLogitBias(req.LogitBias); err != nil {
			return nil, err
		}
		size := len(req.Prompt)
		if size == 0 || size > ctx {
			return nil, fmt.Errorf("nlp/gpu: batch request %d prompt length %d outside [1,%d]", i, size, ctx)
		}
		for _, token := range req.Prompt {
			if token < 0 || token > math.MaxInt32 {
				return nil, fmt.Errorf("nlp/gpu: batch request %d invalid prompt token %d", i, token)
			}
		}
		out[i] = slices.Clone(req.Prompt)
		count := min(req.MaxNew, ctx-size)
		if count <= 0 {
			continue
		}
		if err := checkBatchLoRA(dec, req.LoRA); err != nil {
			return nil, err
		}
		seq := dec.NewSequence()
		if seq == nil {
			return nil, fmt.Errorf("nlp/gpu: no free slot for batch request %d", i)
		}
		if req.LoRA != nil {
			if err := seq.(LoRASequence).SetLoRAScales(req.LoRA); err != nil {
				seq.Release()
				return nil, err
			}
		}
		states[i] = state{end: size + count, seq: seq, control: generation.Resolve(req.Options)}
		active = append(active, i)
	}
	seqs := make([]gpudecode.BatchSequence, len(active))
	if prefiller, ok := dec.(gpudecode.BatchedLlamaPrefiller); ok {
		prompts := make([][]int32, 0, len(active))
		for _, i := range active {
			prefix := requests[i].Prompt[:len(requests[i].Prompt)-1]
			if len(prefix) == 0 {
				continue
			}
			seqs[len(prompts)] = states[i].seq
			tokens := make([]int32, len(prefix))
			for j, token := range prefix {
				tokens[j] = int32(token)
			}
			prompts = append(prompts, tokens)
		}
		if len(prompts) > 0 {
			// Leave each final prompt token for Decode or Logits so the
			// first generated token uses the request's own sampler.
			if _, err := prefiller.Prefill(seqs[:len(prompts)], prompts); err != nil {
				return nil, fmt.Errorf("nlp/gpu: batch prompt prefill: %w", err)
			}
			for _, i := range active {
				states[i].pos = len(requests[i].Prompt) - 1
			}
		}
	}
	inputs := make([]int32, len(active))
	var draw batchIteration
	for len(active) > 0 {
		greedy := true
		for row, i := range active {
			st := &states[i]
			sampler := requests[i].Sampler
			seqs[row] = st.seq
			inputs[row] = int32(out[i][st.pos])
			if st.pos+1 >= len(requests[i].Prompt) && (len(requests[i].LogitBias) != 0 || sampler != nil && !fastGreedySampler(sampler)) {
				greedy = false
			}
		}
		var next []int32
		var width int
		if greedy {
			var err error
			next, err = dec.Decode(seqs[:len(active)], inputs[:len(active)])
			if err != nil {
				return nil, err
			}
		} else {
			result, err := dec.Logits(seqs[:len(active)], inputs[:len(active)])
			if err != nil {
				return nil, err
			}
			var picks []int32
			used := false
			// Callbacks can affect later samples in this same iteration.
			// Preserve the host loop's draw/callback order in that case.
			if !slices.ContainsFunc(active, func(i int) bool { return states[i].control.TokenCallback != nil }) {
				draw.samplingRows = slices.Grow(draw.samplingRows[:0], len(active))[:len(active)]
				for row, i := range active {
					draw.samplingRows[row] = batchSamplingRow{
						history: out[i], sampler: requests[i].Sampler, logprobs: -1, bias: requests[i].LogitBias,
						enabled: states[i].pos+1 >= len(requests[i].Prompt),
					}
				}
				draw.scoreStride = 0
				picks, used, err = draw.maskedDraw(result)
				clear(draw.samplingRows)
				if err != nil {
					result.Free()
					return nil, err
				}
			}
			if used {
				next, greedy = picks, true
			} else {
				width = result.Cols()
				size := result.Rows() * width
				draw.host = slices.Grow(draw.host[:0], size)[:size]
				err = result.DownloadF32(draw.host)
				draw.samplerLogits = slices.Grow(draw.samplerLogits[:0], width)[:width]
			}
			result.Free()
			if err != nil {
				return nil, err
			}
		}
		pending := active[:0]
		for row, i := range active {
			st := &states[i]
			st.pos++
			if st.pos < len(requests[i].Prompt) {
				pending = append(pending, i)
				continue
			}
			sampler := requests[i].Sampler
			var token int
			switch {
			case greedy:
				token = int(next[row])
			default:
				token = sampleBatchRow(sampler, draw.host[row*width:][:width], draw.samplerLogits, out[i], requests[i].LogitBias)
			}
			out[i] = append(out[i], token)
			if st.control.Stop(token, sampler) || len(out[i]) == st.end {
				st.seq.Release()
				st.seq = nil
			} else if token < 0 || token > math.MaxInt32 {
				return nil, fmt.Errorf("nlp/gpu: batch request %d sampled invalid token %d", i, token)
			} else {
				pending = append(pending, i)
			}
		}
		active = pending
	}
	return out, nil
}

func validateBatchLogitBias(bias map[int]float32) error {
	for id, value := range bias {
		if id < 0 || !(value >= -100 && value <= 100) && !hardLogitMask(value) {
			return fmt.Errorf("nlp/gpu: invalid logit bias for token %d", id)
		}
	}
	return nil
}

func hardLogitMask(value float32) bool {
	return math.IsInf(float64(value), -1)
}

func sampleBatchRow(sampler nlp.TokenSampler, row []float32, logits []float64, history []int, bias map[int]float32) int {
	if sampler == nil && len(bias) == 0 {
		return sampling.Argmax(row)
	}
	for i, v := range row {
		logits[i] = float64(v)
	}
	for id, value := range bias {
		if uint(id) < uint(len(logits)) {
			if hardLogitMask(value) {
				logits[id] = math.Inf(-1)
			} else {
				logits[id] += float64(value)
			}
		}
	}
	if sampler == nil {
		return sampling.Argmax(logits)
	}
	return sampler.SampleWithHistory(logits, history)
}
