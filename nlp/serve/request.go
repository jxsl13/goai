package serve

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"math/rand/v2"
	"net/http"
	"slices"
	"strings"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

const (
	minRequestBytes      = 1 << 20
	requestBytesPerToken = 32
)

// textRequestBytes limits a request without media. It grows with the context
// so that a prompt which fits the model also fits the body, as token IDs, as
// text or as escaped Unicode. The rest is for schemas and tools.
func (s *server) textRequestBytes() int64 {
	context := min(int64(s.cfg.Context), (math.MaxInt64-minRequestBytes)/requestBytesPerToken)
	return minRequestBytes + requestBytesPerToken*context
}

// readJSONRequest reads one JSON object of at most limit bytes.
func readJSONRequest[T any](w http.ResponseWriter, r *http.Request, limit int64) (T, error) {
	return decodeJSONRequest[T](w, r, limit, true)
}

// unmarshalStrict refuses fields that v does not have.
func unmarshalStrict(raw json.RawMessage, v any) error {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	return dec.Decode(v)
}

// decodeJSONRequest is readJSONRequest, which refuses unknown fields if strict.
func decodeJSONRequest[T any](w http.ResponseWriter, r *http.Request, limit int64, strict bool) (T, error) {
	var zero T
	var req *T
	if r.Body == nil {
		return zero, fmt.Errorf("missing request body")
	}
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, limit))
	if strict {
		dec.DisallowUnknownFields()
	}
	if err := dec.Decode(&req); err != nil {
		return zero, err
	}
	if req == nil {
		return zero, fmt.Errorf("request body must be a JSON object")
	}
	if err := dec.Decode(new(any)); err != io.EOF {
		return zero, fmt.Errorf("request body must contain one JSON object")
	}
	return *req, nil
}

type generationRequest struct {
	// A raw completion continues the prompt for SentencePiece detokenization.
	continuePrompt bool
	batch          gpu.BatchRequest
	stops          []string
	tools          []json.RawMessage
	ignoreEOS      bool
	// logprobs reports each generated token's log probability.
	logprobs bool
	// reasoning moves a chat reply's thinking block to reasoning_content.
	reasoning *reasoningTags
	// media is the optional image or audio part.
	media *mediaInput
	// prefill is the continued final assistant message, which a
	// non-streamed reply repeats before the generated text as llama-server
	// does.
	prefill *prefillText
	// generated collects the reply's token IDs when it is not nil.
	generated *[]int
	// trace follows a native reply when it is not nil.
	trace *replyTrace
	// matched receives the stop string that ends the reply when it is not nil.
	matched *string
}

type prefillText struct{ content, reasoning string }

// continuation decides, as llama-server, whether the final assistant message
// is continued and whether a generation prompt follows the conversation.
func (s *server) continuation(req completionRequest) (continueFinal, addGeneration bool, err error) {
	addGeneration = req.AddGenerationPrompt == nil || *req.AddGenerationPrompt
	continueFinal = req.ContinueFinalMessage != nil && *req.ContinueFinalMessage
	if n := len(req.Messages); !continueFinal && !s.cfg.Generation.NoAssistantPrefill && req.Messages[n-1].Role == "assistant" {
		if n >= 2 && req.Messages[n-2].Role == "assistant" {
			return false, false, fmt.Errorf("cannot have 2 or more assistant messages at the end of the list")
		}
		continueFinal, addGeneration = true, false
	}
	if continueFinal && addGeneration {
		return false, false, fmt.Errorf("cannot set both add_generation_prompt and continue_final_message to true")
	}
	return continueFinal, addGeneration, nil
}

// reasoningTags are the thinking markers of a chat reply; opened reports
// that the prompt already ends inside the block. Without extract the reply
// stays in content, which then starts with prefix: the block opening the
// prompt ended with, as llama-server returns it.
type reasoningTags struct {
	open, close string
	opened      bool
	// atTag reports that the prompt ends right after the open tag, so the
	// whitespace that starts the reply is dropped from the reasoning.
	atTag bool
	// closed reports that the generation prompt ends with a closed block.
	closed  bool
	extract bool
	prefix  string
}

// maxTopLogprobs is the most candidates the batch scheduler reports.
const maxTopLogprobs = 20

var errContext = errors.New("context length exceeded")

// prepare checks a request and builds its engine request. tokens, if not nil,
// is the prompt. ctx bounds the download of a remote chat image.
func (s *server) prepare(ctx context.Context, req completionRequest, chat bool, tokens []int) (generationRequest, error) {
	var out generationRequest
	out.ignoreEOS = s.cfg.Generation.IgnoreEOS
	if req.IgnoreEOS != nil {
		out.ignoreEOS = *req.IgnoreEOS
	}
	if req.N != nil && *req.N != 1 {
		return out, fmt.Errorf("n must be 1")
	}
	if req.StreamOptions != nil && !req.Stream {
		return out, fmt.Errorf("stream_options requires stream=true")
	}
	top, lpErr := parseLogprobs(req.Logprobs, req.TopLogprobs, chat)
	if lpErr != nil {
		return out, lpErr
	}
	out.logprobs = top >= 0
	if f := req.ResponseFormat; f != nil {
		if !chat || (f.Type != "text" && f.Type != "json_object" && f.Type != "json_schema") {
			return out, fmt.Errorf("response_format supports text, json_object and json_schema on chat completions")
		}
		if f.Type == "json_schema" {
			if f.JSONSchema == nil || !validToolName(f.JSONSchema.Name) || !jsonObject(f.JSONSchema.Schema) {
				return out, fmt.Errorf("json_schema requires a valid name and schema object")
			}
			if err := schemaGrammarInput(f.JSONSchema.Schema); err != nil {
				return out, err
			}
		} else if f.JSONSchema != nil {
			return out, fmt.Errorf("json_schema requires response_format type json_schema")
		}
	}
	var err error
	out.stops, err = parseStops(req.Stop, req.manyStops)
	if err != nil {
		return out, err
	}
	var prompt []int
	var hints promptHints
	if chat {
		if len(req.Prompt) != 0 {
			return out, fmt.Errorf("chat completions require messages")
		}
		prompt, out.tools, out.reasoning, out.media, err = s.chatPrompt(ctx, req, &hints)
		if err == nil {
			out.prefill, err = s.prefillText(req)
		}
		if err == nil && s.cfg.Generation.SkipChatParsing {
			// The reply stays raw content: no tool grammar or parsing, no
			// reasoning split. Keep the prefill until constraints are checked.
			out.tools, out.reasoning = nil, nil
		}
	} else {
		if len(req.Messages) != 0 || len(req.Tools) != 0 || hasJSONValue(req.ToolChoice) ||
			req.MaxCompletionTokens != nil || req.ParallelToolCalls != nil || req.ReasoningEffort != nil || req.ReasoningFormat != nil ||
			req.ContinueFinalMessage != nil || req.AddGenerationPrompt != nil ||
			req.ChatTemplateKwargs != nil || len(req.Modalities) != 0 {
			return out, fmt.Errorf("chat parameters are unsupported on /v1/completions")
		}
		if tokens != nil {
			prompt = tokens
		} else {
			prompt, hints.text, err = s.textPrompt(req.Prompt)
		}
	}
	if err != nil {
		return out, err
	}
	if tokens == nil && s.cfg.BOS != nil && (chat || req.Prompt[0] == '"') && (len(prompt) == 0 || prompt[0] != *s.cfg.BOS) {
		prompt = append([]int{*s.cfg.BOS}, prompt...)
		if hints.shared > 0 {
			hints.shared++
		}
	}
	if len(prompt) == 0 {
		return out, fmt.Errorf("prompt must contain at least one token")
	}
	for _, token := range prompt {
		if token < 0 || token >= s.cfg.Vocabulary {
			return out, fmt.Errorf("prompt token %d is outside the vocabulary", token)
		}
	}
	promptLen := len(prompt)
	if out.media != nil {
		promptLen += len(out.media.suffix)
		for _, token := range out.media.suffix {
			if token < 0 || token >= s.cfg.Vocabulary {
				return out, fmt.Errorf("prompt token %d is outside the vocabulary", token)
			}
		}
	}
	remaining := s.cfg.Context - promptLen
	if remaining <= 0 {
		return out, fmt.Errorf("%w: %d prompt tokens for context %d", errContext, promptLen, s.cfg.Context)
	}
	if req.MaxTokens != nil && req.MaxCompletionTokens != nil {
		return out, fmt.Errorf("set only one of max_tokens and max_completion_tokens")
	}
	room := remaining
	if s.cfg.ContextShift && out.media == nil {
		room = math.MaxInt32 // shifts make room for any length
	}
	maxNew := remaining
	switch n := s.cfg.Generation.MaxTokens; n {
	case 0:
		maxNew = min(256, room)
	case -1:
		maxNew = room
	default:
		maxNew = min(n, room)
	}
	budget := req.MaxTokens
	if budget == nil {
		budget = req.MaxCompletionTokens
	}
	if budget != nil {
		if *budget <= 0 {
			return out, fmt.Errorf("maximum generated tokens must be positive")
		}
		if *budget > room && !req.clampMaxTokens {
			return out, fmt.Errorf("%w: %d prompt tokens and %d output tokens for context %d", errContext, promptLen, *budget, s.cfg.Context)
		}
		maxNew = min(*budget, room)
	}
	sampler, err := makeSampler(req, s.cfg.Generation, nlp.WithInfill(s.infillPiece, s.cfg.EOS...))
	if err != nil {
		return out, err
	}
	base, _ := sampler.(*nlp.Sampler)
	if chain, ok := sampler.(*nlp.SamplerChain); ok {
		base = chain.Sampler
	}
	if base != nil && base.DRYMultiplier > 0 {
		breakers := s.dryBreakers()
		if req.DRYSequenceBreakers != nil {
			breakers = s.tokensWith(req.DRYSequenceBreakers)
		}
		nlp.WithDRYBreakers(breakers...)(base)
	}
	// The default grammar yields to JSON output, tools and ignore_eos, like
	// llama-server's --grammar; response_format "text" keeps it.
	plainText := req.ResponseFormat == nil || req.ResponseFormat.Type == "text"
	// A continued assistant message is already part of the constrained text.
	prefill := ""
	if out.prefill != nil {
		prefill = out.prefill.content
	}
	constrained := false
	if req.grammar != "" || req.schema != nil {
		if out.ignoreEOS {
			return out, fmt.Errorf("constrained output requires end-of-generation tokens")
		}
		if req.schema != nil {
			sampler, err = s.jsonSampler(sampler, &schemaSpec{Schema: req.schema}, "")
		} else {
			sampler, err = s.requestGrammar(sampler, req.grammar)
		}
		if err != nil {
			return out, err
		}
	} else if plainText && s.cfg.Generation.Grammar != "" && len(out.tools) == 0 && !out.ignoreEOS {
		sampler, err = s.grammarSampler(sampler, prefill)
		if err != nil {
			return out, err
		}
		constrained = true
	}
	if req.ResponseFormat != nil && req.ResponseFormat.Type != "text" {
		if out.ignoreEOS {
			return out, fmt.Errorf("structured output requires end-of-generation tokens")
		}
		if len(out.tools) != 0 {
			return out, fmt.Errorf("structured output is unsupported with active tools")
		}
		sampler, err = s.jsonSampler(sampler, req.ResponseFormat.JSONSchema, prefill)
		if err != nil {
			return out, err
		}
		constrained = true
	}
	out.continuePrompt = !chat && !constrained && req.grammar == "" && req.schema == nil
	if constrained {
		// Constrained output cannot close a thinking block, so it is all
		// content even when the prompt opened one.
		if out.prefill != nil && out.prefill.reasoning != "" {
			return out, fmt.Errorf("constrained output cannot continue an assistant message's reasoning")
		}
		out.reasoning = nil
	}
	// A thinking tag may be in the text following a media part.
	history := prompt
	if out.media != nil {
		history = slices.Concat(prompt, out.media.suffix)
	}
	if sampler, err = s.reasoningBudget(req, out.reasoning, sampler, history); err != nil {
		return out, err
	}
	if s.cfg.Generation.SkipChatParsing && out.prefill != nil {
		// Raw replies do not echo a continued thought.
		out.prefill.reasoning = ""
	}
	for id, bias := range req.LogitBias {
		banned := math.IsInf(float64(bias), -1) // JSON cannot ask for it, native requests can
		if id < 0 || id >= s.cfg.Vocabulary || !banned && !(bias >= -100 && bias <= 100) {
			return out, fmt.Errorf("invalid logit_bias for token %d", id)
		}
	}
	bias := req.LogitBias
	if bias == nil {
		bias = s.cfg.Generation.LogitBias
	}
	var options []nlp.GenerateOption
	if out.ignoreEOS && len(s.cfg.EOS) != 0 {
		base := bias
		bias = make(map[int]float32, len(base)+len(s.cfg.EOS))
		maps.Copy(bias, base)
		for _, id := range s.cfg.EOS {
			bias[id] = float32(math.Inf(-1))
		}
	} else if !out.ignoreEOS {
		options = []nlp.GenerateOption{nlp.WithEOS(s.cfg.EOS...)}
	}
	if req.ExpectedOutputTokens < 0 {
		return out, fmt.Errorf("expected_output_tokens must be nonnegative")
	}
	out.batch = gpu.BatchRequest{Priority: req.Priority, ExpectedOutputTokens: req.ExpectedOutputTokens, Prompt: prompt, MaxNew: maxNew, Sampler: sampler, SharedPrefix: hints.shared,
		LogitBias: bias, CachePrompt: req.CachePrompt, Options: options}
	if hints.text != "" {
		out.batch.LookupText = func() []int { return s.unnumbered(hints.text) }
	}
	if out.logprobs {
		out.batch.Logprobs = &top
	}
	out.batch.DisableSpeculation = req.Speculative != nil && !*req.Speculative
	if out.batch.ContextShift, err = s.contextShift(req, len(prompt)); err != nil {
		return out, err
	}
	if out.batch.LoRA, err = s.requestLoRA(req.LoRA); err != nil {
		return out, err
	}
	return out, nil
}

// vocabulary returns every token's text, with "\x00" for empty pieces and EOS
// tokens, which the grammar guides handle separately.
func (s *server) vocabulary() []string {
	s.vocabOnce.Do(func() {
		s.jsonVocabulary = make([]string, s.cfg.Vocabulary)
		// SentencePiece removes one dummy space only at the beginning of a
		// decoded stream. A nonempty preceding piece exposes the text each
		// subsequent ID contributes, just as the response writer sees it.
		var prev []int
		switch s.cfg.Tokenizer.(type) {
		case *nlp.SPM, *nlp.Unigram:
			for id := range s.jsonVocabulary {
				if s.cfg.Tokenizer.Decode([]int{id}) != "" {
					prev = []int{id}
					break
				}
			}
		}
		for id := range s.jsonVocabulary {
			var first, piece string
			if prev == nil {
				first = s.cfg.Tokenizer.Decode([]int{id})
				piece = first
			} else {
				first, piece = s.tokenPieces(prev, id)
			}
			eos := slices.Contains(s.cfg.EOS, id)
			if first == "" || eos {
				first = "\x00"
			}
			if piece == "" || eos {
				piece = "\x00"
			}
			if first != piece && s.jsonInitial == nil {
				s.jsonInitial = slices.Clone(s.jsonVocabulary)
			}
			if s.jsonInitial != nil {
				s.jsonInitial[id] = first
			}
			s.jsonVocabulary[id] = piece
		}
		s.jsonGuide, s.jsonGuideErr = s.withInitialVocabulary(nlp.NewJSONObjectGuide(s.jsonVocabulary))
	})
	return s.jsonVocabulary
}

func (s *server) withInitialVocabulary(guide *nlp.GrammarGuide, err error) (*nlp.GrammarGuide, error) {
	if err != nil || s.jsonInitial == nil {
		return guide, err
	}
	return guide.WithInitialVocabulary(s.jsonInitial)
}

// grammarSampler constrains inner with the default grammar, starting after
// prefill.
func (s *server) grammarSampler(inner nlp.TokenSampler, prefill string) (nlp.TokenSampler, error) {
	s.grammarOnce.Do(func() {
		s.grammarGuide, s.grammarErr = s.withInitialVocabulary(nlp.NewGrammarGuide(s.cfg.Generation.Grammar, s.vocabulary()))
	})
	if s.grammarErr != nil {
		return nil, s.grammarErr
	}
	return s.grammarGuide.SamplerAfter(inner, s.cfg.EOS[0], prefill)
}

// requestGrammar constrains inner with a request's own GBNF grammar.
func (s *server) requestGrammar(inner nlp.TokenSampler, grammar string) (nlp.TokenSampler, error) {
	if len(s.cfg.EOS) == 0 {
		return nil, fmt.Errorf("a grammar requires a model EOS token")
	}
	s.vocabulary()
	// JSON schemas start with a brace, so the prefix keeps the keys apart.
	guide, err := s.schemaGuides.get([]byte("gbnf "+grammar), func() (*nlp.GrammarGuide, int, error) {
		guide, err := s.withInitialVocabulary(nlp.NewGrammarGuide(grammar, s.jsonVocabulary))
		return guide, nlp.GrammarMaskBytes + 128*len(grammar), err
	})
	if err != nil {
		return nil, fmt.Errorf("grammar: %w", err)
	}
	return guide.SamplerAfter(inner, s.cfg.EOS[0], "")
}

// dryBreakers returns the ids of every token whose text contains one of the
// default DRY sequence breakers.
func (s *server) dryBreakers() []int {
	s.breakerOnce.Do(func() {
		s.breakerIDs = s.tokensWith(s.cfg.Generation.DRYBreakers)
	})
	return s.breakerIDs
}

// tokensWith returns the ids of every token whose text contains one of parts.
func (s *server) tokensWith(parts []string) (ids []int) {
	if len(parts) == 0 {
		return nil
	}
	for id := range s.cfg.Vocabulary {
		text := s.cfg.Tokenizer.Decode([]int{id})
		if slices.ContainsFunc(parts, func(b string) bool { return strings.Contains(text, b) }) {
			ids = append(ids, id)
		}
	}
	return ids
}

// infillPiece is the text that a token adds inside a reply. It is empty for
// control tokens that replies leave out.
func (s *server) infillPiece(id int) string { return s.tokenPiece([]int{id}, id) }

func (s *server) jsonSampler(inner nlp.TokenSampler, schema *schemaSpec, prefill string) (nlp.TokenSampler, error) {
	if len(s.cfg.EOS) == 0 {
		return nil, fmt.Errorf("structured output requires a model EOS token")
	}
	s.vocabulary()
	var guide *nlp.GrammarGuide
	var err error
	if schema == nil {
		guide, err = s.jsonGuide, s.jsonGuideErr
	} else {
		guide, err = s.schemaGuides.get(schema.Schema, func() (*nlp.GrammarGuide, int, error) {
			guide, size, err := compileSchemaGuide(schema.Schema, s.jsonVocabulary)
			guide, err = s.withInitialVocabulary(guide, err)
			return guide, size, err
		})
	}
	if err != nil {
		return nil, err
	}
	return guide.SamplerAfter(inner, s.cfg.EOS[0], prefill)
}

func (s *server) textPrompt(raw json.RawMessage) ([]int, string, error) {
	var text string
	switch {
	case len(raw) > 0 && raw[0] == '"' && json.Unmarshal(raw, &text) == nil:
		return s.cfg.Tokenizer.Encode(text), text, nil
	case len(raw) > 0 && raw[0] == '[':
		var ids []int
		if err := json.Unmarshal(raw, &ids); err == nil && len(ids) > 0 {
			return ids, "", nil
		}
	}
	return nil, "", fmt.Errorf("prompt must be a string or a single token array")
}

// parseStops reads a stop string or a list. OpenAI allows four nonempty
// strings; llama-server, with many, any number and skips empty ones.
func parseStops(raw json.RawMessage, many bool) ([]string, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	var list []string
	if raw[0] == '"' {
		var stop string
		if err := json.Unmarshal(raw, &stop); err != nil {
			return nil, err
		}
		list = []string{stop}
	} else if err := json.Unmarshal(raw, &list); err != nil {
		return nil, fmt.Errorf("stop must be a string or an array of strings")
	}
	if many {
		return slices.DeleteFunc(list, func(stop string) bool { return stop == "" }), nil
	}
	if len(list) > 4 || slices.Contains(list, "") {
		return nil, fmt.Errorf("stop accepts at most four nonempty strings")
	}
	return list, nil
}

// maxDRYBreakers is llama.cpp's LLAMA_DRY_MAX_SEQ_BREAKERS.
const maxDRYBreakers = 64

func makeSampler(req completionRequest, defaults GenerationDefaults, chain ...nlp.SamplerChainOption) (nlp.TokenSampler, error) {
	var seed uint64
	switch {
	case req.Seed != nil && *req.Seed != -1: // -1 is random, as in llama-server
		seed = uint64(*req.Seed)
	case defaults.Seed != nil:
		seed = *defaults.Seed
	default:
		seed = rand.Uint64()
	}
	sampler := nlp.NewSampler(seed, defaults.SamplerOptions...)
	if req.RepeatPenalty != nil {
		p := *req.RepeatPenalty
		if p < 0 || math.IsInf(p, 0) || math.IsNaN(p) {
			return nil, fmt.Errorf("repeat_penalty must be finite and nonnegative")
		}
		nlp.WithRepeatPenalty(p)(sampler)
	}
	if req.TopK != nil {
		if *req.TopK < 0 {
			return nil, fmt.Errorf("top_k must be nonnegative")
		}
		nlp.WithTopK(*req.TopK)(sampler)
	}
	for _, f := range []struct {
		name      string
		value     *float64
		low, high float64
		option    func(float64) nlp.SamplerOption
	}{
		{"temperature", req.Temperature, 0, 2, nlp.WithTemperature},
		{"top_p", req.TopP, 0, 1, nlp.WithTopP},
		{"min_p", req.MinP, 0, 1, nlp.WithMinP},
		{"frequency_penalty", req.FrequencyPenalty, -2, 2, nlp.WithFrequencyPenalty},
		{"presence_penalty", req.PresencePenalty, -2, 2, nlp.WithPresencePenalty},
		{"typical_p", req.Typical, 0, 1, nlp.WithTypical},
		{"top_n_sigma", req.TopNSigma, -math.MaxFloat64, math.MaxFloat64, nlp.WithTopNSigma},
		{"xtc_probability", req.XTCProbability, 0, 1, nlp.WithXTC},
		{"xtc_threshold", req.XTCThreshold, 0, 1, nlp.WithXTCThreshold},
		{"dynatemp_range", req.DynaTempRange, 0, math.MaxFloat64, func(v float64) nlp.SamplerOption {
			return func(s *nlp.Sampler) { s.DynaTempRange = v }
		}},
		{"dynatemp_exponent", req.DynaTempExponent, math.SmallestNonzeroFloat64, math.MaxFloat64, func(v float64) nlp.SamplerOption {
			return func(s *nlp.Sampler) { s.DynaTempExp = v }
		}},
		{"dry_multiplier", req.DRYMultiplier, 0, math.MaxFloat64, nlp.WithDRY},
		{"dry_base", req.DRYBase, 1, math.MaxFloat64, nlp.WithDRYBase},
	} {
		if f.value != nil {
			if *f.value < f.low || *f.value > f.high {
				return nil, fmt.Errorf("%s must be in [%g,%g]", f.name, f.low, f.high)
			}
			f.option(*f.value)(sampler)
		}
	}
	if n := cmp.Or(req.RepeatLastN, defaults.RepeatLastN); n != nil {
		switch {
		case *n < 0 || *n > math.MaxInt32:
			return nil, fmt.Errorf("repeat_last_n must be between 0 and %d", math.MaxInt32)
		case *n == 0:
			// A zero sampler window means all history. Clear the penalties
			// instead so greedy decoding can skip history processing.
			sampler.RepeatPenalty = 1
			sampler.FreqPenalty = 0
			sampler.PresencePenalty = 0
		default:
			sampler.PenaltyLastN = *n
		}
	}
	if n := req.DRYAllowedLength; n != nil {
		if *n < 1 {
			return nil, fmt.Errorf("dry_allowed_length must be positive")
		}
		sampler.DRYAllowedLen = *n
	}
	if n := cmp.Or(req.DRYPenaltyLastN, defaults.DRYLastN); n != nil {
		switch {
		case *n < -1:
			return nil, fmt.Errorf("dry_penalty_last_n must be at least -1")
		case *n == 0:
			sampler.DRYMultiplier = 0
		default:
			sampler.DRYRange = max(*n, 0)
		}
	}
	if b := req.DRYSequenceBreakers; b != nil && (len(b) == 0 || len(b) > maxDRYBreakers || slices.Contains(b, "")) {
		return nil, fmt.Errorf("dry_sequence_breakers must hold 1 to %d nonempty strings", maxDRYBreakers)
	}
	mode, eta, tau, err := mirostatParameters(req, defaults)
	if err != nil {
		return nil, err
	}
	if mode != 0 {
		return nlp.NewMirostat(seed, nlp.WithMirostatEta(eta), nlp.WithMirostatTau(tau),
			nlp.WithLlamaMirostat(mode, sampler.Temperature)), nil
	}
	stages := defaults.Samplers
	if req.Samplers != nil {
		stages = req.Samplers
	}
	if stages == nil {
		return sampler, nil
	}
	target, decay := -1.0, 0.9
	if v := cmp.Or(req.AdaptiveTarget, defaults.AdaptiveTarget); v != nil {
		target = *v
	}
	if v := cmp.Or(req.AdaptiveDecay, defaults.AdaptiveDecay); v != nil {
		decay = *v
	}
	if !(target <= 1) {
		return nil, fmt.Errorf("adaptive_target must be at most 1")
	}
	if !(decay >= 0 && decay <= 0.99) {
		return nil, fmt.Errorf("adaptive_decay must be in [0,0.99]")
	}
	return nlp.NewSamplerChain(sampler, stages, append(chain, nlp.WithAdaptiveP(target, decay))...), nil
}

func mirostatParameters(req completionRequest, defaults GenerationDefaults) (mode int, eta, tau float64, err error) {
	mode, eta, tau = defaults.Mirostat, 0.1, 5
	if req.Mirostat != nil {
		mode = *req.Mirostat
	}
	if value := cmp.Or(req.MirostatEta, defaults.MirostatEta); value != nil {
		eta = *value
	}
	if value := cmp.Or(req.MirostatTau, defaults.MirostatTau); value != nil {
		tau = *value
	}
	switch {
	case mode < 0 || mode > 2:
		err = fmt.Errorf("mirostat must be 0, 1 or 2")
	case !(eta >= 0 && eta <= math.MaxFloat32):
		err = fmt.Errorf("mirostat_eta must be a nonnegative finite float32")
	case !(tau >= 0 && tau <= math.MaxFloat32):
		err = fmt.Errorf("mirostat_tau must be a nonnegative finite float32")
	}
	return mode, eta, tau, err
}

func hasJSONValue(value json.RawMessage) bool {
	return len(value) != 0 && string(value) != "null"
}

func disableToolChoice(raw json.RawMessage) (bool, error) {
	if !hasJSONValue(raw) {
		return false, nil
	}
	if raw[0] == '{' {
		return false, fmt.Errorf("named function tool_choice is unsupported")
	}
	var choice string
	if err := json.Unmarshal(raw, &choice); err != nil {
		return false, fmt.Errorf("tool_choice must be a string or a named function object")
	}
	switch choice {
	case "none":
		return true, nil
	case "auto":
		return false, nil
	case "required":
		return false, fmt.Errorf("tool_choice required is unsupported")
	default:
		return false, fmt.Errorf("unknown tool_choice %q", choice)
	}
}

// requestThinking resolves the thinking mode and the reasoning effort level
// given to the template. reasoning_effort "none" or "off" turns thinking off;
// "minimal" does too and other levels turn it on, and every level but none
// and off reaches the template, which may refuse it as llama-server's does.
func requestThinking(req completionRequest, template *nlp.ChatTemplate, enabled *bool, effort string) (*bool, string, error) {
	if req.ReasoningEffort != nil {
		effort = *req.ReasoningEffort
		switch effort {
		case "none", "off":
			enabled, effort = new(false), ""
		case "minimal":
			enabled = new(false)
		case "low", "medium", "high", "xhigh", "max":
			enabled = new(true)
		default:
			return nil, "", fmt.Errorf("unsupported reasoning_effort %q", *req.ReasoningEffort)
		}
	}
	if req.ChatTemplateKwargs != nil && req.ChatTemplateKwargs.EnableThinking != nil {
		enabled = req.ChatTemplateKwargs.EnableThinking
		if !*enabled && req.ReasoningEffort == nil {
			effort = "" // the server's default level is for thinking replies
		}
	}
	if enabled != nil && *enabled && !template.SupportsThinking() {
		return nil, "", fmt.Errorf("thinking is unsupported by the %s template", template.Family())
	}
	return enabled, effort, nil
}

func (s *server) chatPrompt(ctx context.Context, req completionRequest, hints *promptHints) ([]int, []json.RawMessage, *reasoningTags, *mediaInput, error) {
	prompt, tools, text, media, err := s.renderChat(ctx, req, hints)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	format := s.cfg.Generation.ReasoningFormat
	if req.ReasoningFormat != nil {
		format = *req.ReasoningFormat
	}
	extract, err := reasoningFormat(format)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	open, close, ok := s.cfg.Template.ReasoningTags()
	if !ok {
		return prompt, tools, nil, media, nil
	}
	// The prompt ends inside a thinking block when its last open tag follows
	// its last close tag: a thinking generation prompt or a continued thought.
	start, end := strings.LastIndex(text, open), strings.LastIndex(text, close)
	trimmed := strings.TrimRight(text, reasoningSpace)
	tags := &reasoningTags{open: open, close: close, extract: extract,
		opened: start > end, atTag: strings.HasSuffix(trimmed, open)}
	// Qwen can end its generation prompt with an empty thinking block.
	// Only that block belongs to the new reply, never a previous thought.
	tags.closed = start >= 0 && start+len(open) <= end && strings.HasSuffix(trimmed, close) &&
		strings.Trim(text[start+len(open):end], reasoningSpace) == ""
	if (tags.opened || tags.closed) && !extract {
		tags.prefix = text[start:]
	}
	return prompt, tools, tags, media, nil
}

// prefillText is the continued final message the reply repeats; nil when
// the reply does not continue one. renderChat has validated the request.
func (s *server) prefillText(req completionRequest) (*prefillText, error) {
	continueFinal, _, err := s.continuation(req)
	if err != nil || !continueFinal {
		return nil, err
	}
	last := req.Messages[len(req.Messages)-1]
	content, err := messageText(last.Content)
	if err != nil {
		return nil, err
	}
	if content == "" && last.ReasoningContent != nil && *last.ReasoningContent != "" {
		return &prefillText{reasoning: *last.ReasoningContent}, nil
	}
	return &prefillText{content: content}, nil
}

func (s *server) renderChat(ctx context.Context, req completionRequest, hints *promptHints) ([]int, []json.RawMessage, string, *mediaInput, error) {
	tpl := s.cfg.Template
	if tpl == nil {
		return nil, nil, "", nil, fmt.Errorf("chat requires a model template; set --chat-template FAMILY")
	}
	if len(req.Messages) == 0 {
		return nil, nil, "", nil, fmt.Errorf("chat requires nonempty messages")
	}
	if len(req.Modalities) != 0 && !slices.Equal(req.Modalities, []string{"text"}) {
		return nil, nil, "", nil, fmt.Errorf(`modalities only supports ["text"]`)
	}
	noTools, err := disableToolChoice(req.ToolChoice)
	if err != nil {
		return nil, nil, "", nil, err
	}
	family := tpl.Family()
	supportsTools := family == "qwen3" || family == "qwen35" || family == "qwen38" || family == "qwen4" || family == "nemotron-h"
	if len(req.Tools) != 0 && !supportsTools {
		return nil, nil, "", nil, fmt.Errorf("tools are unsupported by the %s template", family)
	}
	var tools []json.RawMessage
	declared := make(map[string]bool)
	for _, tool := range req.Tools {
		f := tool.Function
		if tool.Type != "function" || !validToolName(f.Name) || declared[f.Name] ||
			(f.Strict != nil && *f.Strict) || (len(f.Parameters) > 0 && !jsonObject(f.Parameters)) {
			return nil, nil, "", nil, fmt.Errorf("invalid or unsupported function declaration %q", f.Name)
		}
		declared[f.Name] = true
		if s.containsReservedMarker(f.Name) || s.containsReservedMarker(f.Description) ||
			jsonContainsMarker(f.Parameters, s.containsReservedMarker) {
			return nil, nil, "", nil, fmt.Errorf("tool declaration contains a reserved template marker")
		}
		raw, err := json.Marshal(tool)
		if err != nil {
			return nil, nil, "", nil, err
		}
		tools = append(tools, raw)
	}
	messages := make([]nlp.ChatMessage, len(req.Messages))
	var media *mediaPart
	pending := make(map[string]bool)
	var order []string
	for i, m := range req.Messages {
		content, part, err := s.messageContent(m.Content)
		if part != nil {
			switch {
			case m.Role != "user":
				err = fmt.Errorf("only user messages can carry media")
			case media != nil:
				err = fmt.Errorf("only one media part per request is supported")
			default:
				media = part
			}
		}
		if err != nil {
			return nil, nil, "", nil, fmt.Errorf("message %d content: %w", i, err)
		}
		if s.containsReservedMarker(content) {
			return nil, nil, "", nil, fmt.Errorf("message %d contains a reserved template marker", i)
		}
		if len(pending) > 0 && m.Role != "tool" {
			return nil, nil, "", nil, fmt.Errorf("message %d must follow pending tool calls with tool results", i)
		}
		if (m.Role != "assistant" && len(m.ToolCalls) != 0) || (m.Role != "tool" && m.ToolCallID != "") {
			return nil, nil, "", nil, fmt.Errorf("message %d has inconsistent tool fields", i)
		}
		role := m.Role
		if i == 0 && role == "developer" {
			role = "system"
		}
		messages[i] = nlp.ChatMessage{Role: role, Content: content}
		if m.ReasoningContent != nil {
			if m.Role != "assistant" {
				return nil, nil, "", nil, fmt.Errorf("message %d: only assistant messages carry reasoning_content", i)
			}
			if s.containsReservedMarker(*m.ReasoningContent) {
				return nil, nil, "", nil, fmt.Errorf("message %d reasoning_content contains a reserved template marker", i)
			}
			messages[i].ReasoningContent = m.ReasoningContent
		}
		if m.Role == "tool" {
			if len(order) == 0 || m.ToolCallID != order[0] {
				return nil, nil, "", nil, fmt.Errorf("message %d must follow tool call order", i)
			}
			delete(pending, m.ToolCallID)
			order = order[1:]
		}
		for _, call := range m.ToolCalls {
			a := json.RawMessage(call.Function.Arguments)
			if !supportsTools || call.Type != "function" || call.ID == "" || pending[call.ID] ||
				!validToolName(call.Function.Name) || !jsonObject(a) {
				return nil, nil, "", nil, fmt.Errorf("message %d contains an invalid tool call", i)
			}
			if s.containsReservedMarker(call.Function.Name) || jsonContainsMarker(a, s.containsReservedMarker) {
				return nil, nil, "", nil, fmt.Errorf("message %d tool call contains a reserved template marker", i)
			}
			pending[call.ID] = true
			order = append(order, call.ID)
			messages[i].ToolCalls = append(messages[i].ToolCalls, nlp.ChatToolCall{Name: call.Function.Name, Arguments: a})
		}
	}
	if len(pending) != 0 {
		return nil, nil, "", nil, fmt.Errorf("missing tool results")
	}
	if noTools {
		tools = nil
	}
	continueFinal, addGeneration, err := s.continuation(req)
	if err != nil {
		return nil, nil, "", nil, err
	}
	options := []nlp.ChatRenderOption{nlp.WithChatTools(tools...)}
	if addGeneration {
		options = append(options, nlp.WithGenerationPrompt())
	}
	if continueFinal {
		options = append(options, nlp.WithContinueFinalMessage())
	}
	thinking, effort, err := requestThinking(req, tpl, s.cfg.Generation.EnableThinking, s.cfg.Generation.ReasoningEffort)
	if err != nil {
		return nil, nil, "", nil, err
	}
	if thinking != nil {
		options = append(options, nlp.WithThinking(*thinking))
	}
	if effort != "" {
		options = append(options, nlp.WithReasoningEffort(effort))
	}
	preserve := s.cfg.Generation.PreserveReasoning
	if req.ChatTemplateKwargs != nil && req.ChatTemplateKwargs.PreserveReasoning != nil {
		preserve = req.ChatTemplateKwargs.PreserveReasoning
	}
	if preserve != nil {
		options = append(options, nlp.WithPreserveReasoning(*preserve))
	}
	text, err := tpl.Render(messages, options...)
	if err != nil {
		return nil, nil, "", nil, err
	}
	if media == nil {
		*hints = promptHints{s.sharedPrefix(messages, tools, text, options), text}
		return s.cfg.Tokenizer.EncodeSpecial(text), tools, text, nil, nil
	}
	var start, end string
	if media.audio != nil {
		start, end = s.cfg.Audio.Start, s.cfg.Audio.End
	} else {
		start, end = s.cfg.Vision.Start, s.cfg.Vision.End
	}
	prefix, suffix, err := s.splitMediaPrompt(text, start, end)
	if err != nil {
		return nil, nil, "", nil, err
	}
	input := &mediaInput{suffix: suffix}
	if media.audio != nil {
		input.samples, err = media.audio.decode()
	} else {
		input.image, err = s.cfg.Vision.decodeImage(ctx, media.url)
	}
	if err != nil {
		return nil, nil, "", nil, err
	}
	return prefix, tools, text, input, nil
}

func messageText(raw json.RawMessage) (string, error) {
	var text string
	if len(raw) == 0 {
		return text, nil
	}
	if raw[0] != '[' {
		if err := json.Unmarshal(raw, &text); err != nil {
			return "", fmt.Errorf("expected text")
		}
		return text, nil
	}
	var parts []struct {
		Type string  `json:"type"`
		Text *string `json:"text"`
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&parts); err != nil {
		return "", fmt.Errorf("expected text parts: %w", err)
	}
	var joined strings.Builder
	for _, part := range parts {
		if part.Type != "text" || part.Text == nil {
			return "", fmt.Errorf("only text parts are supported")
		}
		joined.WriteString(*part.Text)
	}
	return joined.String(), nil
}

func jsonObject(raw []byte) bool {
	raw = bytes.TrimSpace(raw)
	return len(raw) > 0 && raw[0] == '{' && json.Valid(raw)
}

func validToolName(name string) bool {
	if len(name) == 0 || len(name) > 64 {
		return false
	}
	for _, c := range name {
		if !(c >= 'A' && c <= 'Z' || c >= 'a' && c <= 'z' || c >= '0' && c <= '9' || c == '_' || c == '-') {
			return false
		}
	}
	return true
}

func (s *server) containsReservedMarker(text string) bool {
	if s.cfg.Tokenizer.ContainsControlToken(text) {
		return true
	}
	for _, marker := range s.templateMarkers {
		if strings.Contains(text, marker) {
			return true
		}
	}
	return false
}

func jsonContainsMarker(raw []byte, contains func(string) bool) bool {
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	for {
		value, err := decoder.Token()
		if err != nil {
			return err != io.EOF
		}
		if text, ok := value.(string); ok && contains(text) {
			return true
		}
	}
}

// parseLogprobs returns the number of top candidates to report, or -1 when
// the request asks for no logprobs. Chat requests use logprobs: true with
// top_logprobs; text completions use logprobs: N. Like llama-server, counts
// above the supported maximum are clamped.
func parseLogprobs(raw json.RawMessage, top *int, chat bool) (int, error) {
	if !chat {
		if top != nil {
			return -1, fmt.Errorf("top_logprobs applies to chat completions; use logprobs: N")
		}
		if !hasJSONValue(raw) {
			return -1, nil
		}
		var n int
		if err := json.Unmarshal(raw, &n); err != nil || n < 0 {
			return -1, fmt.Errorf("logprobs must be a nonnegative integer")
		}
		return min(n, maxTopLogprobs), nil
	}
	enabled := false
	if hasJSONValue(raw) {
		if err := json.Unmarshal(raw, &enabled); err != nil {
			return -1, fmt.Errorf("logprobs must be a boolean")
		}
	}
	if top != nil && !enabled {
		return -1, fmt.Errorf("top_logprobs requires logprobs to be set to true")
	}
	if !enabled {
		return -1, nil
	}
	n := 0
	if top != nil {
		if *top < 0 {
			return -1, fmt.Errorf("top_logprobs must be nonnegative")
		}
		n = min(*top, maxTopLogprobs)
	}
	return n, nil
}

// contextShift resolves a request's n_keep and n_discard as llama-server
// does: BOS is kept on top of n_keep, and -1 keeps the whole prompt, BOS
// included, plus one more token.
func (s *server) contextShift(req completionRequest, promptTokens int) (*gpu.ContextShift, error) {
	if !s.cfg.ContextShift {
		return nil, nil
	}
	keep, discard := s.cfg.Generation.Keep, 0
	if req.NKeep != nil {
		keep = *req.NKeep
	}
	if req.NDiscard != nil {
		discard = *req.NDiscard
	}
	if keep < -1 || discard < 0 {
		return nil, fmt.Errorf("n_keep must be at least -1 and n_discard at least 0")
	}
	if keep == -1 {
		keep = promptTokens
	}
	if s.cfg.BOS != nil && keep < math.MaxInt {
		keep++
	}
	return &gpu.ContextShift{Keep: keep, Discard: discard}, nil
}
