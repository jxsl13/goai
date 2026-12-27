package serve

import (
	"encoding/json"
	"errors"
	"fmt"

	"github.com/jxsl13/goai/nlp"
)

type completionRequest struct {
	Model               string          `json:"model"`
	Prompt              json.RawMessage `json:"prompt"`
	Messages            []inputMessage  `json:"messages"`
	MaxTokens           *int            `json:"max_tokens"`
	MaxCompletionTokens *int            `json:"max_completion_tokens"`
	Temperature         *float64        `json:"temperature"`
	Mirostat            *int            `json:"mirostat"`
	MirostatEta         *float64        `json:"mirostat_eta"`
	MirostatTau         *float64        `json:"mirostat_tau"`
	TopP                *float64        `json:"top_p"`
	TopK                *int            `json:"top_k"`
	MinP                *float64        `json:"min_p"`
	FrequencyPenalty    *float64        `json:"frequency_penalty"`
	PresencePenalty     *float64        `json:"presence_penalty"`
	RepeatPenalty       *float64        `json:"repeat_penalty"`
	RepeatLastN         *int            `json:"repeat_last_n"`
	LogitBias           map[int]float32 `json:"logit_bias"`
	Seed                *int64          `json:"seed"`
	N                   *int            `json:"n"`
	Stop                json.RawMessage `json:"stop"`
	Stream              bool            `json:"stream"`
	StreamOptions       *streamOptions  `json:"stream_options"`
	Tools               []functionTool  `json:"tools"`
	ToolChoice          json.RawMessage `json:"tool_choice"`
	ParallelToolCalls   *bool           `json:"parallel_tool_calls"`
	ReasoningEffort     *string         `json:"reasoning_effort"`
	ReasoningFormat     *string         `json:"reasoning_format"`
	// ReasoningBudgetTokens (or ThinkingBudgetTokens) limits a chat reply's
	// thinking block as llama-server does; -1 uses the server default.
	ReasoningBudgetTokens  *int    `json:"reasoning_budget_tokens"`
	ThinkingBudgetTokens   *int    `json:"thinking_budget_tokens"`
	ReasoningBudgetMessage *string `json:"reasoning_budget_message"`
	// ContinueFinalMessage and AddGenerationPrompt control how a final
	// assistant message is rendered, as in llama-server.
	ContinueFinalMessage *bool               `json:"continue_final_message"`
	AddGenerationPrompt  *bool               `json:"add_generation_prompt"`
	ChatTemplateKwargs   *chatTemplateKwargs `json:"chat_template_kwargs"`
	Modalities           []string            `json:"modalities"`
	ResponseFormat       *responseFormat     `json:"response_format"`
	Logprobs             json.RawMessage     `json:"logprobs"`
	TopLogprobs          *int                `json:"top_logprobs"`
	Speculative          *bool               `json:"speculative"`
	CachePrompt          *bool               `json:"cache_prompt"`
	NKeep                *int                `json:"n_keep"`
	NDiscard             *int                `json:"n_discard"`
	IgnoreEOS            *bool               `json:"ignore_eos"`
	LoRA                 []loraEntry         `json:"lora"`

	// clampMaxTokens shortens MaxTokens to the room in the context instead of
	// refusing the request.
	clampMaxTokens bool
	// manyStops lifts OpenAI's limit of four stop strings.
	manyStops bool
	// grammar (GBNF) or schema constrains a text completion.
	grammar string
	schema  json.RawMessage

	Priority             int `json:"priority"`
	ExpectedOutputTokens int `json:"expected_output_tokens"`

	// Sampling settings of llama-server.
	Typical             *float64 `json:"typical_p"`
	TopNSigma           *float64 `json:"top_n_sigma"`
	XTCProbability      *float64 `json:"xtc_probability"`
	XTCThreshold        *float64 `json:"xtc_threshold"`
	DynaTempRange       *float64 `json:"dynatemp_range"`
	DynaTempExponent    *float64 `json:"dynatemp_exponent"`
	DRYMultiplier       *float64 `json:"dry_multiplier"`
	DRYBase             *float64 `json:"dry_base"`
	DRYAllowedLength    *int     `json:"dry_allowed_length"`
	DRYPenaltyLastN     *int     `json:"dry_penalty_last_n"`
	DRYSequenceBreakers []string `json:"dry_sequence_breakers"`

	// Samplers is the order of the filters: a list of names, or a string
	// with one letter per filter.
	Samplers samplerOrder `json:"samplers"`
	// As in llama-server, adaptive-p runs only if Samplers lists it.
	AdaptiveTarget *float64 `json:"adaptive_target"`
	AdaptiveDecay  *float64 `json:"adaptive_decay"`

	// gollama picks the device that samples itself.
	BackendSampling json.RawMessage `json:"backend_sampling"`

	// These client parameters do not affect local generation.
	User             json.RawMessage `json:"user"`
	Store            json.RawMessage `json:"store"`
	Metadata         json.RawMessage `json:"metadata"`
	ServiceTier      json.RawMessage `json:"service_tier"`
	PromptCacheKey   json.RawMessage `json:"prompt_cache_key"`
	SafetyIdentifier json.RawMessage `json:"safety_identifier"`
}

// samplerOrder is llama-server's "samplers" field. It is nil if the request
// does not set it, and empty if the request turns every filter off.
type samplerOrder []nlp.SamplerStage

// UnmarshalJSON reads an array of names or a string of letters.
func (o *samplerOrder) UnmarshalJSON(data []byte) error {
	var names []string
	var sequence *string
	var err error
	if json.Unmarshal(data, &sequence) == nil {
		if sequence != nil {
			*o, err = nlp.ParseSamplerSequence(*sequence)
		}
	} else if json.Unmarshal(data, &names) == nil {
		*o, err = nlp.ParseSamplerStages(names...)
	} else {
		return errors.New("samplers must be an array of names or a string of letters")
	}
	if err != nil {
		return fmt.Errorf("samplers: %w", err)
	}
	return nil
}

// loraEntry sets one adapter's scale, as in llama-server's "lora" field.
type loraEntry struct {
	ID    int     `json:"id"`
	Scale float32 `json:"scale"`
}

type chatTemplateKwargs struct {
	EnableThinking    *bool `json:"enable_thinking"`
	PreserveReasoning *bool `json:"preserve_reasoning"`
}

type responseFormat struct {
	Type       string      `json:"type"`
	JSONSchema *schemaSpec `json:"json_schema"`
}

type schemaSpec struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Strict      *bool           `json:"strict"`
	Schema      json.RawMessage `json:"schema"`
}

type streamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

type inputMessage struct {
	Role       string          `json:"role"`
	Content    json.RawMessage `json:"content"`
	ToolCallID string          `json:"tool_call_id"`
	ToolCalls  []toolCall      `json:"tool_calls"`
	// ReasoningContent is an earlier assistant turn's thinking.
	ReasoningContent *string `json:"reasoning_content"`
}

type functionTool struct {
	Type     string             `json:"type"`
	Function functionDefinition `json:"function"`
}

type functionDefinition struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
	Strict      *bool           `json:"strict,omitempty"`
}

type toolCall struct {
	Index    *int           `json:"index,omitempty"`
	ID       string         `json:"id"`
	Type     string         `json:"type"`
	Function calledFunction `json:"function"`
}

type calledFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type message struct {
	Role             string     `json:"role,omitempty"`
	Content          *string    `json:"content"`
	ReasoningContent *string    `json:"reasoning_content,omitempty"`
	ToolCalls        []toolCall `json:"tool_calls,omitempty"`
}

type choice struct {
	Index        int      `json:"index"`
	Text         *string  `json:"text,omitempty"`
	Message      *message `json:"message,omitempty"`
	Delta        *message `json:"delta,omitempty"`
	FinishReason *string  `json:"finish_reason"`
	Logprobs     any      `json:"logprobs"`
}

// choiceLogprobs is llama-server's logprobs object, used by chat and text
// completions alike.
type choiceLogprobs struct {
	Content []tokenLogprob `json:"content"`
}

type tokenLogprob struct {
	ID          int          `json:"id"`
	Token       string       `json:"token"`
	Bytes       []int        `json:"bytes"`
	Logprob     float64      `json:"logprob"`
	TopLogprobs []topLogprob `json:"top_logprobs"`
}

type topLogprob struct {
	ID      int     `json:"id"`
	Token   string  `json:"token"`
	Bytes   []int   `json:"bytes"`
	Logprob float64 `json:"logprob"`
}

type usage struct {
	PromptTokens      int                     `json:"prompt_tokens"`
	CompletionTokens  int                     `json:"completion_tokens"`
	TotalTokens       int                     `json:"total_tokens"`
	PromptDetails     *promptTokenDetails     `json:"prompt_tokens_details,omitempty"`
	CompletionDetails *completionTokenDetails `json:"completion_tokens_details,omitempty"`
}

type completionTokenDetails struct {
	AcceptedPredictionTokens int `json:"accepted_prediction_tokens"`
	RejectedPredictionTokens int `json:"rejected_prediction_tokens"`
}

type promptTokenDetails struct {
	CachedTokens int `json:"cached_tokens"`
}

type completionResponse struct {
	ID      string   `json:"id"`
	Object  string   `json:"object"`
	Created int64    `json:"created"`
	Model   string   `json:"model"`
	Choices []choice `json:"choices"`
	Usage   *usage   `json:"usage,omitempty"`
}

type errorResponse struct {
	Error apiError `json:"error"`
}

type apiError struct {
	Message string `json:"message"`
	Type    string `json:"type"`
	Code    string `json:"code"`
	Param   any    `json:"param"`
}
