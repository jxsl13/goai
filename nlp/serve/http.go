// Package serve exposes a local OpenAI-compatible text inference API.
// It renders GGUF chat prompts, admits requests to an inference engine, and
// translates generated token IDs into JSON replies or server-sent events.
//
// In plain terms, point an OpenAI client at this handler's local URL and
// select the configured model ID to run requests against your own checkpoint.
//
// Further reading: https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
package serve

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"net/http"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// Stream supplies generated token IDs and returns io.EOF after successful completion.
type Stream interface {
	Next(context.Context) (int, error)
}

// Engine admits requests and releases their resources when the request context ends.
type Engine interface {
	Submit(context.Context, gpu.BatchRequest) (Stream, error)
}

// EmbeddingEngine returns one vector for each sequence in input order.
type EmbeddingEngine interface {
	Embed(context.Context, [][]int) ([][]float32, error)
}

// Tokenizer encodes plain and template-rendered text and decodes token IDs.
type Tokenizer interface {
	Encode(string) []int
	EncodeSpecial(string) []int
	// ContainsControlToken reports tokenizer control or unknown markers.
	ContainsControlToken(string) bool
	Decode([]int) string
}

// GenerationDefaults provides values for omitted completion request fields.
type GenerationDefaults struct {
	// EnableThinking sets the default for chat. Nil uses the model template default.
	EnableThinking *bool
	// ReasoningFormat selects how chat replies return a thinking block, as
	// llama-server's --reasoning-format: "none" leaves it in content; "",
	// "auto", "deepseek" and "deepseek-legacy" move it to reasoning_content.
	ReasoningFormat string
	// NoAssistantPrefill renders a final assistant message as a complete
	// turn and opens a new one, as llama-server's --no-prefill-assistant.
	// By default the reply continues that message.
	NoAssistantPrefill bool
	// ReasoningEffort is the reasoning effort level given to the chat
	// template when a request sends no reasoning_effort, as llama-server's
	// --reasoning-effort. Empty keeps the template default. Unlike the
	// request field it does not change the thinking mode.
	ReasoningEffort string
	// Special prints control tokens in replies, as llama-server's --special.
	// By default a generated control token adds no text, except the markers
	// the template's reply parsers need ([nlp.ChatTemplate.PreservedTokens]).
	Special bool
	// SkipChatParsing returns everything the model writes as content, as
	// llama-server's --skip-chat-parsing: the prompt still declares tools
	// and opens thinking, but replies are neither split into
	// reasoning_content nor parsed into tool_calls, and a request's
	// reasoning_format is ignored.
	SkipChatParsing bool
	// PreserveReasoning sets whether assistant reasoning before the last
	// user message stays in the prompt, as llama-server's
	// --reasoning-preserve; a request's chat_template_kwargs
	// preserve_reasoning overrides it. Nil keeps each template's default.
	PreserveReasoning *bool
	// ReasoningBudget limits the tokens of a chat reply's thinking block,
	// as llama-server's --reasoning-budget: once it is spent the reply is
	// made to write ReasoningBudgetMessage and close the block. Zero closes
	// it at once; nil leaves thinking unrestricted. A request's
	// reasoning_budget_tokens overrides it.
	ReasoningBudget *int
	// ReasoningBudgetMessage is written before the forced end of a thinking
	// block, as llama-server's --reasoning-budget-message.
	ReasoningBudgetMessage string
	// IgnoreEOS masks end-of-generation tokens by default.
	IgnoreEOS bool
	// Keep is the default n_keep under Config.ContextShift: the prompt
	// tokens after BOS a shift never drops, or -1 for the whole prompt.
	Keep int
	// MaxTokens is the default output budget. Zero uses 256 and -1 uses the
	// remaining context, or no limit under Config.ContextShift.
	MaxTokens int
	// Seed is optional. A nil seed samples from a new random sequence for each request.
	Seed *uint64
	// SamplerOptions configure the sampler before request-specific options are applied.
	SamplerOptions []nlp.SamplerOption
	// Samplers is the order of the filters, as in llama-server's --samplers.
	// Nil keeps the order of the sampler that SamplerOptions configure. Fields
	// in a request override it and the two settings below.
	Samplers []nlp.SamplerStage
	// AdaptiveTarget and AdaptiveDecay configure [nlp.StageAdaptiveP]. Nil
	// uses llama.cpp's defaults: -1, which disables it, and 0.9.
	AdaptiveTarget, AdaptiveDecay *float64
	// RepeatLastN sets the history window for repetition, frequency and
	// presence penalties. Zero disables them. Nil keeps the sampler window.
	// A request's repeat_last_n overrides this default.
	RepeatLastN *int
	// Mirostat selects the llama.cpp sampling mode. Zero uses the regular sampler.
	Mirostat int
	// MirostatEta sets the adaptation rate. Nil uses 0.1.
	MirostatEta *float64
	// MirostatTau sets the target surprise in bits. Nil uses 5.
	MirostatTau *float64
	// LogitBias applies to requests that send no logit_bias of their own; a
	// request's logit_bias replaces it. Biases are in [-100, 100] or −Inf.
	LogitBias map[int]float32
	// Grammar is a GBNF grammar that constrains requests without a
	// response_format, tools or ignore_eos. The model needs an EOS token.
	Grammar string
	// DRYLastN limits the history that DRY scans. Zero disables DRY, and -1
	// scans everything. Nil keeps the range of the sampler.
	DRYLastN *int
	// DRYBreakers are strings at which DRY repetition matches stop, as
	// llama.cpp's dry_sequence_breakers: every token whose text contains one
	// of them is a breaker.
	DRYBreakers []string
}

// Config configures a single-model HTTP handler.
type Config struct {
	// SSEPingInterval sends an SSE comment after this much idle time during
	// streaming generation. Nonpositive values disable keepalives.
	SSEPingInterval time.Duration
	// Model is the name returned in replies and advertised by /v1/models.
	Model string
	// Aliases are additional names that route to Model.
	Aliases []string
	// AllowAnyModelName routes requests to Model regardless of the requested name.
	AllowAnyModelName bool
	// Context is the total prompt and generation capacity in tokens.
	Context int
	// Vocabulary is the number of token IDs understood by the model.
	Vocabulary int
	// BOS, when present, is inserted once before text or chat prompts.
	BOS *int
	// EOS lists terminal tokens that end generation and are omitted from text.
	EOS []int
	// Tokenizer encodes requests and decodes replies.
	Tokenizer Tokenizer
	// Template renders chat messages. A nil template permits text completions.
	Template *nlp.ChatTemplate
	// Engine owns the inference request lifecycle.
	Engine Engine
	// Generation controls default completion settings.
	Generation GenerationDefaults
	// Embedder enables /v1/embeddings, /embeddings and /embedding.
	Embedder EmbeddingEngine
	// EmbeddingSuffix is appended to tokenized text inputs.
	EmbeddingSuffix []int
	// Reranking, when present with an Embedder, serves llama-server's
	// /rerank, /reranking, /v1/rerank and /v1/reranking. The Embedder then
	// returns one score per prompt as the first value of each vector.
	Reranking *Reranking
	// Vision, when present, accepts one image per chat request
	// (llama-server's --mmproj); it needs Engine and Template.
	Vision *Vision
	// Audio accepts a WAV recording in a chat message.
	Audio *Audio
	// PrefillToolTurn, when present, receives a request whose prompt starts
	// the conversation's next one, once a reply has called a tool. An engine
	// can evaluate it while the tool runs. The server calls it only when the
	// next prompt will differ from the tokens just generated, which happens
	// when the client leaves out the reasoning, and when no other request has
	// arrived. See [gpu.BatchScheduler.Prefill].
	PrefillToolTurn func(gpu.BatchRequest)
	// Metrics, when present, reports scheduler state for /metrics.
	Metrics func() gpu.BatchMetrics
	// DisableMetrics returns HTTP 501 from /metrics instead of exposing counters.
	DisableMetrics bool
	// LoRA lists the adapters the engine loaded, in load order. Every
	// request then carries one scale per adapter in gpu.BatchRequest.LoRA:
	// a named model, the request's own "lora" list, or the server-wide scales that
	// POST /lora-adapters sets.
	LoRA []LoRAAdapter
	// FIM, when present, enables llama-server's /infill with these markers.
	FIM *FIMTokens
	// SPMInfill puts the suffix before the prefix in /infill prompts, as
	// llama-server's --spm-infill does.
	SPMInfill bool
	// ContextShift lets generation run past the context, as llama-server's
	// --context-shift: a full request drops old tokens (gpu.ContextShift),
	// max_tokens may exceed the room the prompt leaves, and a server-wide
	// MaxTokens of -1 generates until a stop. Requests choose the kept and
	// dropped token counts with n_keep and n_discard.
	ContextShift bool
	// InfillBatch bounds the prefix and suffix /infill keeps, as
	// llama-server's batch size does; 0 uses its default of 2048.
	InfillBatch int
}

// LoRAAdapter describes one adapter loaded by the engine.
type LoRAAdapter struct {
	// Name optionally exposes this adapter as a generation model. Selecting
	// it applies only this adapter at scale 1, independent of server defaults.
	Name string
	// Path names the adapter in GET /lora-adapters.
	Path string
	// Scale is the starting server-wide scale.
	Scale float32
}

type server struct {
	cfg             Config
	created         int64
	templateMarkers []string
	stats           serverMetrics
	vocabOnce       sync.Once
	jsonInitial     []string
	jsonVocabulary  []string
	jsonGuide       *nlp.GrammarGuide
	jsonGuideErr    error
	schemaGuides    guideCache
	systemPrompt    atomic.Pointer[tokenizedPrefix]
	grammarOnce     sync.Once
	grammarGuide    *nlp.GrammarGuide
	grammarErr      error
	breakerOnce     sync.Once
	breakerIDs      []int
	loraModels      map[string]int
	loraMu          sync.Mutex
	loraScales      []float32
}

// New returns a handler for models, chat, completions, health and metrics.
func New(cfg Config) (http.Handler, error) {
	if cfg.Model == "" || cfg.Context < 2 || cfg.Vocabulary < 1 || cfg.Tokenizer == nil || (cfg.Engine == nil && cfg.Embedder == nil) {
		return nil, fmt.Errorf("serve: model, context, vocabulary, tokenizer and an inference engine are required")
	}
	if cfg.Generation.MaxTokens < -1 {
		return nil, fmt.Errorf("serve: invalid default output token budget %d", cfg.Generation.MaxTokens)
	}
	if budget := cfg.Generation.ReasoningBudget; budget != nil {
		if *budget < -1 {
			return nil, fmt.Errorf("serve: invalid default reasoning budget %d", *budget)
		}
		cfg.Generation.ReasoningBudget = new(*budget)
	}
	if enabled := cfg.Generation.EnableThinking; enabled != nil {
		if *enabled && !cfg.Template.SupportsThinking() {
			return nil, fmt.Errorf("serve: the configured chat template does not support thinking")
		}
		cfg.Generation.EnableThinking = new(*enabled)
	}
	if _, err := reasoningFormat(cfg.Generation.ReasoningFormat); err != nil {
		return nil, fmt.Errorf("serve: %w", err)
	}
	if effort := cfg.Generation.ReasoningEffort; effort != "" && cfg.Template != nil {
		// Fail at startup for a level the template refuses.
		probe := []nlp.ChatMessage{{Role: "user", Content: "probe"}}
		if _, err := cfg.Template.Render(probe, nlp.WithGenerationPrompt(), nlp.WithReasoningEffort(effort)); err != nil {
			return nil, fmt.Errorf("serve: default reasoning effort: %w", err)
		}
	}
	if cfg.Generation.Seed != nil {
		cfg.Generation.Seed = new(*cfg.Generation.Seed)
	}
	if _, _, _, err := mirostatParameters(completionRequest{}, cfg.Generation); err != nil {
		return nil, fmt.Errorf("serve: invalid generation defaults: %w", err)
	}
	if cfg.Generation.MirostatEta != nil {
		cfg.Generation.MirostatEta = new(*cfg.Generation.MirostatEta)
	}
	if cfg.Generation.MirostatTau != nil {
		cfg.Generation.MirostatTau = new(*cfg.Generation.MirostatTau)
	}
	if n := cfg.Generation.RepeatLastN; n != nil {
		if *n < 0 || *n > math.MaxInt32 {
			return nil, fmt.Errorf("serve: invalid default repeat_last_n %d", *n)
		}
		cfg.Generation.RepeatLastN = new(*n)
	}
	cfg.Generation.SamplerOptions = slices.Clone(cfg.Generation.SamplerOptions)
	cfg.Generation.Samplers = slices.Clone(cfg.Generation.Samplers)
	for _, v := range []**float64{&cfg.Generation.AdaptiveTarget, &cfg.Generation.AdaptiveDecay} {
		if *v != nil {
			*v = new(**v)
		}
	}
	cfg.Generation.LogitBias = maps.Clone(cfg.Generation.LogitBias)
	for id, bias := range cfg.Generation.LogitBias {
		if id < 0 || id >= cfg.Vocabulary || !(bias >= -100 && bias <= 100 || math.IsInf(float64(bias), -1)) {
			return nil, fmt.Errorf("serve: invalid default logit bias %g for token %d", bias, id)
		}
	}
	if cfg.Generation.Grammar != "" {
		if len(cfg.EOS) == 0 {
			return nil, fmt.Errorf("serve: a default grammar requires a model EOS token")
		}
		if _, err := nlp.NewGrammarGuide(cfg.Generation.Grammar, nil); err != nil {
			return nil, fmt.Errorf("serve: default grammar: %w", err)
		}
	}
	if n := cfg.Generation.DRYLastN; n != nil {
		if *n < -1 {
			return nil, fmt.Errorf("serve: invalid default DRY range %d", *n)
		}
		cfg.Generation.DRYLastN = new(*n)
	}
	cfg.Generation.DRYBreakers = slices.Clone(cfg.Generation.DRYBreakers)
	if slices.Contains(cfg.Generation.DRYBreakers, "") {
		return nil, fmt.Errorf("serve: empty DRY sequence breaker")
	}
	cfg.Aliases = slices.Clone(cfg.Aliases)
	for i, alias := range cfg.Aliases {
		if alias == "" || alias == cfg.Model || slices.Contains(cfg.Aliases[:i], alias) {
			return nil, fmt.Errorf("serve: invalid or repeated model alias %q", alias)
		}
	}
	if cfg.FIM != nil {
		fim := *cfg.FIM
		if fim.Pre < 0 || fim.Suf < 0 || fim.Mid < 0 || max(fim.Pre, fim.Suf, fim.Mid, fim.Rep, fim.Sep) >= cfg.Vocabulary {
			return nil, fmt.Errorf("serve: invalid fill-in-the-middle token IDs")
		}
		cfg.FIM = &fim
	}
	cfg.EOS = slices.Clone(cfg.EOS)
	for _, id := range cfg.EOS {
		if id < 0 || id >= cfg.Vocabulary {
			return nil, fmt.Errorf("serve: invalid EOS token %d", id)
		}
	}
	if cfg.BOS != nil {
		id := *cfg.BOS
		if id < 0 || id >= cfg.Vocabulary {
			return nil, fmt.Errorf("serve: invalid BOS token %d", id)
		}
		cfg.BOS = &id
	}
	cfg.EmbeddingSuffix = slices.Clone(cfg.EmbeddingSuffix)
	for _, id := range cfg.EmbeddingSuffix {
		if id < 0 || id >= cfg.Vocabulary {
			return nil, fmt.Errorf("serve: invalid embedding suffix token %d", id)
		}
	}
	if r := cfg.Reranking; r != nil {
		if cfg.Embedder == nil {
			return nil, fmt.Errorf("serve: reranking needs an embedding engine")
		}
		copied := *r
		if copied.Template == "" && (copied.EOS < 0 || copied.EOS >= cfg.Vocabulary || copied.SEP != nil && (*copied.SEP < 0 || *copied.SEP >= cfg.Vocabulary)) {
			return nil, fmt.Errorf("serve: invalid reranking tokens")
		}
		if copied.SEP != nil {
			copied.SEP = new(*copied.SEP)
		}
		cfg.Reranking = &copied
	}
	if v := cfg.Vision; v != nil {
		if v.Engine == nil || cfg.Engine == nil || cfg.Template == nil || v.MaxBytes < 0 || v.MaxPixels < 0 {
			return nil, fmt.Errorf("serve: vision needs an image engine, a text engine and a chat template")
		}
		copied := *v
		cfg.Vision = &copied
	}
	if a := cfg.Audio; a != nil {
		if a.Engine == nil || cfg.Engine == nil || cfg.Template == nil || a.MaxBytes < 0 {
			return nil, fmt.Errorf("serve: audio needs an audio engine, a text engine and a chat template")
		}
		copied := *a
		if id := a.TranscriptStart; id != nil {
			if *id < 0 || *id >= cfg.Vocabulary {
				return nil, fmt.Errorf("serve: invalid audio transcript token")
			}
			copied.TranscriptStart = new(*id)
		}
		if copied.MaxBytes == 0 {
			copied.MaxBytes = 32 << 20
		}
		cfg.Audio = &copied
	}
	cfg.LoRA = slices.Clone(cfg.LoRA)
	if len(cfg.LoRA) != 0 && cfg.Engine == nil {
		return nil, fmt.Errorf("serve: LoRA adapters need an inference engine")
	}
	s := &server{cfg: cfg, created: time.Now().Unix()}
	for i, a := range cfg.LoRA {
		if a.Name != "" {
			if s.loraModels == nil {
				s.loraModels = make(map[string]int)
			}
			if _, exists := s.loraModels[a.Name]; exists || strings.TrimSpace(a.Name) != a.Name || a.Name == cfg.Model || slices.Contains(cfg.Aliases, a.Name) {
				return nil, fmt.Errorf("serve: invalid or repeated LoRA model name %q", a.Name)
			}
			s.loraModels[a.Name] = i
		}
		if !validLoRAScale(a.Scale) {
			return nil, fmt.Errorf("serve: invalid scale %g for LoRA adapter %q", a.Scale, a.Path)
		}
		s.loraScales = append(s.loraScales, a.Scale)
	}
	if cfg.Template != nil {
		s.templateMarkers = cfg.Template.SpecialTokens()
	}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", s.health)
	mux.HandleFunc("GET /v1/health", s.health)
	if cfg.DisableMetrics {
		mux.HandleFunc("GET /metrics", func(w http.ResponseWriter, _ *http.Request) {
			writeError(w, http.StatusNotImplemented, "metrics_disabled", "This server does not support the metrics endpoint")
		})
	} else {
		mux.HandleFunc("GET /metrics", s.metrics)
	}
	mux.HandleFunc("GET /v1/models", s.models)
	mux.HandleFunc("GET /models", s.models)
	mux.HandleFunc("POST /tokenize", s.tokenize)
	mux.HandleFunc("POST /detokenize", s.detokenize)
	if cfg.Engine != nil {
		// llama-server also serves these paths without /v1. Its other short
		// paths answer in a different format.
		for _, prefix := range []string{"", "/v1"} {
			mux.HandleFunc("POST "+prefix+"/chat/completions", func(w http.ResponseWriter, r *http.Request) {
				s.complete(w, r, true)
			})
			mux.HandleFunc("POST "+prefix+"/chat/completions/input_tokens", s.countChatTokens)
			mux.HandleFunc("POST "+prefix+"/responses", s.responses)
			mux.HandleFunc("POST "+prefix+"/responses/input_tokens", s.countResponseTokens)
		}
		mux.HandleFunc("POST /apply-template", s.applyTemplate)
		mux.HandleFunc("POST /v1/messages", s.messages)
		mux.HandleFunc("POST /v1/messages/count_tokens", s.countMessageTokens)
		mux.HandleFunc("POST /v1/completions", func(w http.ResponseWriter, r *http.Request) {
			s.complete(w, r, false)
		})
		mux.HandleFunc("POST /completion", s.completion)
		mux.HandleFunc("POST /completions", s.completion)
		mux.HandleFunc("POST /infill", s.infill)
		mux.HandleFunc("GET /lora-adapters", s.listLoRA)
		mux.HandleFunc("POST /lora-adapters", s.setLoRA)
	}
	if cfg.Embedder != nil && cfg.Reranking != nil {
		for _, path := range []string{"/rerank", "/reranking", "/v1/rerank", "/v1/reranking"} {
			mux.HandleFunc("POST "+path, s.rerank)
		}
	} else if cfg.Embedder != nil {
		for path, native := range map[string]bool{"/v1/embeddings": false, "/embeddings": true, "/embedding": true} {
			mux.HandleFunc("POST "+path, func(w http.ResponseWriter, r *http.Request) { s.embed(w, r, native) })
		}
	}
	return mux, nil
}

func (s *server) health(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (s *server) models(w http.ResponseWriter, _ *http.Request) {
	type model struct {
		ID      string `json:"id"`
		Object  string `json:"object"`
		Created int64  `json:"created"`
		OwnedBy string `json:"owned_by"`
	}
	data := []model{{s.cfg.Model, "model", s.created, "goai"}}
	for _, alias := range s.cfg.Aliases {
		data = append(data, model{alias, "model", s.created, "goai"})
	}
	for _, a := range s.cfg.LoRA {
		if a.Name != "" {
			data = append(data, model{a.Name, "model", s.created, "goai"})
		}
	}
	writeJSON(w, http.StatusOK, struct {
		Object string  `json:"object"`
		Data   []model `json:"data"`
	}{"list", data})
}

func (s *server) acceptsModel(name string) bool {
	return s.cfg.AllowAnyModelName || name == s.cfg.Model || slices.Contains(s.cfg.Aliases, name)
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, code, message string) {
	if other, ok := w.(interface{ writeAPIError(int, string) }); ok {
		other.writeAPIError(status, message)
		return
	}
	kind := "invalid_request_error"
	if status == http.StatusNotImplemented {
		kind = "not_supported_error"
	} else if status >= 500 {
		kind = "server_error"
	} else if status == http.StatusTooManyRequests {
		kind = "rate_limit_error"
	}
	writeJSON(w, status, errorResponse{Error: apiError{Message: message, Type: kind, Code: code}})
}

// ErrInvalidRequest marks an engine error the request caused, such as an
// image the projector cannot use; the server answers 400 with its message.
var ErrInvalidRequest = errors.New("invalid request")

func writeEngineError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, ErrInvalidRequest):
		writeError(w, http.StatusBadRequest, "invalid_request", err.Error())
	case errors.Is(err, gpu.ErrBatchQueueFull):
		writeError(w, http.StatusTooManyRequests, "queue_full", err.Error())
	case errors.Is(err, gpu.ErrBatchSchedulerClosed):
		writeError(w, http.StatusServiceUnavailable, "engine_unavailable", err.Error())
	case errors.Is(err, context.Canceled):
		return
	default:
		writeError(w, http.StatusInternalServerError, "generation_failed", err.Error())
	}
}
