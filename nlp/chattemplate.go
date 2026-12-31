package nlp

import (
	"encoding/json"
	"fmt"
	"slices"
	"sort"
	"strings"
)

// ChatMessage is one turn of a conversation for ChatTemplate rendering: a Role
// ("system", "user", "assistant", or "tool") and its Content text.
// Qwen3 and Nemotron-H renderers also use reasoning content and tool calls.
type ChatMessage struct {
	// Role identifies the message author: system, user, assistant, or tool.
	Role string
	// Content is the text of the message.
	Content string
	// A nil ReasoningContent lets templates that support inline reasoning
	// extract it from Content. A pointer to an empty string disables extraction.
	ReasoningContent *string
	// ToolCalls are the function calls produced by an assistant.
	ToolCalls []ChatToolCall
}

// ChatToolCall holds a function name and its JSON argument object.
// Object member order is preserved for templates that render ordered parameters.
type ChatToolCall struct {
	// Name is the function to call.
	Name string
	// Arguments is a JSON object with the function's parameter values.
	Arguments json.RawMessage
}

// ChatTemplate renders a conversation into the exact prompt string an instruction-tuned
// model was trained on (§T576). Every model family wraps turns in its own control tokens
// — ChatML's <|im_start|>, Llama-3's <|start_header_id|>, Gemma's <start_of_turn>,
// Mistral's [INST], Phi-3's <|user|> — and getting them wrong silently degrades the
// model. GGUF files ship the template as Jinja source under "tokenizer.chat_template";
// DetectChatTemplate maps that source onto one of the native renderers here, which
// reproduce the HF transformers apply_chat_template reference output byte for byte
// (golden-tested against jinja2 renders of the real repo templates).
//
// Supported families (the names NewChatTemplate accepts): "chatml" (Qwen2/2.5 class),
// "qwen3", "qwen35", "qwen38", "qwen4", "lfm2", "lfm2moe", and "lfm3" (Liquid text chat).
// System and turn formatting also supports "llama3" (Meta-Llama-3-Instruct), "gemma" (gemma-it), "gemma4" (text chat), "mistral"
// (Mistral-7B-Instruct-v0.3 class), "phi3" (Phi-3-instruct), "phi4" (Phi-4-mini-instruct), "granite"
// (IBM Granite 3.x instruct), "granite4" (Granite 4.2 text chat), "nemotron" (Mini 4B text chat), "nemotron-h" (Nano 4B text chat), "olmo2" (allenai OLMo-2 Instruct), "deepseek" (DeepSeek-V2/V3 chat), "zephyr" (Zephyr / StableLM-2-Zephyr class),
// "hunyuan-dense" (Tencent Hunyuan 0.5B–4B class, Hy-MT 1.5–3 1.8B: <｜hy_User｜>/<｜hy_Assistant｜>), and
// "hunyuan-moe" (Hunyuan-A13B and Hunyuan-7B class, Hy-MT3-7B: <|startoftext|>…<|extra_0|>).
// The family names follow llama.cpp's chat-template names.
//
// Family quirks are preserved faithfully: llama3/gemma trim message content; gemma and
// mistral reject non-alternating user/assistant turns and have no system role — a
// leading system message is folded into the first user turn (llama.cpp behavior);
// mistral's trailing "[/INST]" already IS the generation prompt, so WithGenerationPrompt
// adds nothing there; phi3 appends its <|endoftext|> EOS when no generation prompt is
// requested (as the reference template does). Templates that render a BOS string
// (llama3 "<|begin_of_text|>", gemma "<bos>", mistral "<s>") do so by default — pass
// WithoutBOS when the tokenizer inserts the BOS token itself.
type ChatTemplate struct {
	family      string
	omitPhi4EOS bool // the Phi-4-mini GGUF template omits the training EOS
	// noThinkingSwitch marks Qwen3-2507 Instruct: the Qwen3 template without
	// enable_thinking, so the generation prompt never closes a thought.
	noThinkingSwitch bool
}

// chatRenderCfg collects the ChatRenderOption flags for one Render call.
type chatRenderCfg struct {
	generationPrompt bool
	continueFinal    bool
	withoutBOS       bool
	thinking         *bool
	effort           string
	preserve         *bool
	tools            []json.RawMessage
}

// ChatRenderOption configures one ChatTemplate.Render call.
type ChatRenderOption func(*chatRenderCfg)

// WithGenerationPrompt appends the family's assistant-turn opener (e.g.
// "<|im_start|>assistant\n") so the model continues as the assistant — the
// add_generation_prompt=true mode used for inference.
func WithGenerationPrompt() ChatRenderOption {
	return func(c *chatRenderCfg) { c.generationPrompt = true }
}

// WithContinueFinalMessage renders the last message, which must be an
// assistant turn without tool calls, as the start of the reply: the prompt
// ends after its content, with no turn end and no generation prompt, so the
// model continues it. This is llama-server's prefill of a trailing assistant
// message. When that message has only reasoning_content, the prompt ends
// inside its thinking block instead. Do not combine it with
// [WithGenerationPrompt].
func WithContinueFinalMessage() ChatRenderOption {
	return func(c *chatRenderCfg) { c.continueFinal = true }
}

// continueMarker stands in for the end of the continued message while the
// family renderer formats it; no message can contain it.
const continueMarker = "\x00goai:continue\x00"

// WithoutBOS suppresses the beginning-of-sequence STRING some templates render (llama3
// "<|begin_of_text|>", gemma "<bos>", mistral "<s>"). Use it when the tokenizer adds the
// BOS token itself — otherwise the sequence would start with two.
func WithoutBOS() ChatRenderOption {
	return func(c *chatRenderCfg) { c.withoutBOS = true }
}

// WithThinking controls thinking for Qwen3, Gemma 4, Granite 4, Nemotron-H, and Liquid thinking templates. Without this option,
// the renderer uses the checkpoint family's default.
func WithThinking(enabled bool) ChatRenderOption {
	return func(c *chatRenderCfg) { c.thinking = &enabled }
}

// WithReasoningEffort passes a reasoning effort level to the template, as
// llama-server's reasoning_effort template argument. Qwen3.8 accepts xhigh
// (its default), medium and low. Qwen4 accepts xhigh, high (its default), low
// and off. Both reject other levels; templates without effort levels ignore
// it.
func WithReasoningEffort(level string) ChatRenderOption {
	return func(c *chatRenderCfg) { c.effort = level }
}

// WithPreserveReasoning sets whether assistant reasoning before the last user
// message stays in the prompt, as llama-server's preserve_reasoning template
// argument (--reasoning-preserve). Without it each template keeps its own
// default: Qwen3.8 preserves the reasoning, Granite 4.2 and Nemotron-H drop it. Other
// templates ignore it.
func WithPreserveReasoning(preserve bool) ChatRenderOption {
	return func(c *chatRenderCfg) { c.preserve = &preserve }
}

// WithChatTools sets the JSON function declarations for a tool-capable template.
func WithChatTools(tools ...json.RawMessage) ChatRenderOption {
	return func(c *chatRenderCfg) { c.tools = tools }
}

var chatTemplateFamilies = [...]string{
	"chatml", "qwen3", "qwen35", "qwen38", "qwen4", "llama3", "gemma", "gemma4",
	"mistral", "phi3", "phi4", "granite", "granite4", "nemotron", "nemotron-h", "olmo2", "deepseek", "zephyr", "lfm2", "lfm2moe", "lfm3",
	"hunyuan-dense", "hunyuan-moe",
}

// NewChatTemplate returns the native renderer for a known family name: "chatml",
// "qwen3", "qwen35", "qwen38", "qwen4", "llama3", "gemma", "gemma4", "mistral", "phi3", "phi4",
// "granite", "granite4", "nemotron", "nemotron-h", "olmo2", "deepseek", "zephyr", "lfm2", "lfm2moe", "lfm3",
// "hunyuan-dense", or "hunyuan-moe".
// Select "olmo2", "deepseek" and "zephyr" explicitly because their markers
// overlap with other families.
func NewChatTemplate(family string) (*ChatTemplate, error) {
	if slices.Contains(chatTemplateFamilies[:], family) {
		return &ChatTemplate{family: family}, nil
	}
	return nil, fmt.Errorf("nlp: NewChatTemplate: unknown family %q (valid families: %s)", family, strings.Join(chatTemplateFamilies[:], ", "))
}

// DetectChatTemplate maps Jinja template source (the GGUF "tokenizer.chat_template"
// value) onto a native renderer by its distinctive control tokens. Unknown templates
// return an error CONTAINING THE RAW JINJA so callers can fall back to their own
// handling rather than silently mis-prompting the model.
//
// # The failure mode this CANNOT catch
//
// Detection is a substring match on marker tokens, and the returned renderer is a
// hand-written Go implementation of that family — the actual Jinja is never
// interpreted. Non-detection is therefore safe (it errors), but MIS-detection is
// not: a fine-tune shipping a customized variant of a known family still matches
// that family, and its customizations are silently ignored. The result is a
// plausible, well-formed prompt that differs from what the model was tuned on, with
// no error.
//
// Interpreting the Jinja for real is the only complete fix and is out of scope for a
// zero-dependency library. So if prompt fidelity matters for your model, check
// [ChatTemplate.Family] against what you expect and compare a rendered sample to the
// template's own output — do not assume a successful detection means an exact match.
func DetectChatTemplate(jinja string) (*ChatTemplate, error) {
	switch {
	case strings.Contains(jinja, "<extra_id_0>System") && strings.Contains(jinja, "<extra_id_1>User") && strings.Contains(jinja, "<extra_id_1>Assistant"):
		return &ChatTemplate{family: "nemotron"}, nil
	case strings.Contains(jinja, "<|turn>") && strings.Contains(jinja, "<|channel>"):
		if strings.Contains(jinja, "continue_same_model_turn") && strings.Contains(jinja, "<|think|>") {
			return &ChatTemplate{family: "gemma4"}, nil
		}
		return nil, fmt.Errorf("nlp: DetectChatTemplate: unrecognized Gemma 4 chat template; raw jinja: %s", jinja)
	case strings.Contains(jinja, "<|im_start|>") && strings.Contains(jinja, "Conflicting thinking settings"):
		if strings.Contains(jinja, "Reasoning effort is set to") && strings.Contains(jinja, "<function={function-name}>") {
			return &ChatTemplate{family: "qwen4"}, nil
		}
		return nil, fmt.Errorf("nlp: DetectChatTemplate: unrecognized Qwen4 chat template; raw jinja: %s", jinja)
	case strings.Contains(jinja, "<|im_start|>") && strings.Contains(jinja, "preserve_thinking") && strings.Contains(jinja, "last_user_index"):
		if strings.Contains(jinja, "enable_thinking") {
			return &ChatTemplate{family: "lfm3"}, nil
		}
		if strings.Contains(jinja, "CONTINUE_FINAL_MESSAGE_TAG") {
			return &ChatTemplate{family: "lfm2moe"}, nil
		}
		return nil, fmt.Errorf("nlp: DetectChatTemplate: unrecognized Liquid chat template; raw jinja: %s", jinja)
	case strings.Contains(jinja, "<|im_start|>") && strings.Contains(jinja, "enable_thinking"):
		switch {
		case strings.Contains(jinja, "truncate_history_thinking") && strings.Contains(jinja, "last_user_idx") && strings.Contains(jinja, "tool_to_json"):
			return &ChatTemplate{family: "granite4"}, nil
		case strings.Contains(jinja, "truncate_history_thinking") && strings.Contains(jinja, "last_user_idx") &&
			strings.Contains(jinja, "render_extra_keys") && strings.Contains(jinja, "<function=") &&
			strings.Contains(jinja, "<think></think>") && strings.Contains(jinja, `system_message = ""`):
			return &ChatTemplate{family: "nemotron-h"}, nil
		case strings.Contains(jinja, "resolved_reasoning_effort") && strings.Contains(jinja, "last_query_index"):
			return &ChatTemplate{family: "qwen38"}, nil
		case strings.Contains(jinja, "last_query_index") && strings.Contains(jinja, "render_content") && strings.Contains(jinja, "<function="):
			return &ChatTemplate{family: "qwen35"}, nil
		case strings.Contains(jinja, "last_query_index") && strings.Contains(jinja, "reasoning_content"):
			return &ChatTemplate{family: "qwen3"}, nil
		default:
			return nil, fmt.Errorf("nlp: DetectChatTemplate: unrecognized thinking ChatML template; raw jinja: %s", jinja)
		}
	case strings.Contains(jinja, "<|im_start|>") && strings.Contains(jinja, "last_query_index") && strings.Contains(jinja, "reasoning_content") &&
		!strings.Contains(jinja, "render_content") && !strings.Contains(jinja, "<function="):
		// Qwen3-2507 Instruct: the Qwen3 template without the enable_thinking switch.
		return &ChatTemplate{family: "qwen3", noThinkingSwitch: true}, nil
	case strings.Contains(jinja, "<|im_start|>") && strings.Contains(jinja, "keep_past_thinking") && strings.Contains(jinja, "last_assistant_index"):
		return &ChatTemplate{family: "lfm2"}, nil
	case strings.Contains(jinja, "<|im_start|>"):
		return &ChatTemplate{family: "chatml"}, nil
	case strings.Contains(jinja, "<|start_header_id|>"):
		return &ChatTemplate{family: "llama3"}, nil
	case strings.Contains(jinja, "<start_of_turn>"):
		return &ChatTemplate{family: "gemma"}, nil
	case strings.Contains(jinja, "<|assistant|>") && strings.Contains(jinja, "<|/tool|>") &&
		strings.Contains(jinja, "+ '|>' + message['content'] + '<|end|>'"):
		return &ChatTemplate{family: "phi4", omitPhi4EOS: !strings.Contains(jinja, "{{ eos_token }}")}, nil
	case strings.Contains(jinja, "<|user|>") && strings.Contains(jinja, "<|end|>"):
		return &ChatTemplate{family: "phi3"}, nil
	case strings.Contains(jinja, "[INST]"):
		return &ChatTemplate{family: "mistral"}, nil
	case strings.Contains(jinja, "<|start_of_role|>"):
		return &ChatTemplate{family: "granite"}, nil
	case strings.Contains(jinja, hyUser) && strings.Contains(jinja, hyAssistant) && strings.Contains(jinja, hyTurnEnd):
		return &ChatTemplate{family: "hunyuan-dense"}, nil
	case strings.Contains(jinja, hyMoEBOS) && strings.Contains(jinja, hyMoESystemEnd) && strings.Contains(jinja, hyMoEUserEnd):
		return &ChatTemplate{family: "hunyuan-moe"}, nil
	}
	return nil, fmt.Errorf("nlp: DetectChatTemplate: unrecognized chat template; raw jinja: %s", jinja)
}

// ChatTemplateFromGGUF reads the "tokenizer.chat_template" key from GGUF metadata (the
// gguf.File.Metadata map) and detects the family. Missing or non-string values error.
func ChatTemplateFromGGUF(metadata map[string]any) (*ChatTemplate, error) {
	v, ok := metadata["tokenizer.chat_template"]
	if !ok {
		return nil, fmt.Errorf("nlp: ChatTemplateFromGGUF: metadata has no tokenizer.chat_template key")
	}
	jinja, ok := v.(string)
	if !ok {
		return nil, fmt.Errorf("nlp: ChatTemplateFromGGUF: tokenizer.chat_template is %T, want string", v)
	}
	template, err := DetectChatTemplate(jinja)
	if err != nil {
		return nil, fmt.Errorf("nlp: ChatTemplateFromGGUF: valid families: %s: %w", strings.Join(chatTemplateFamilies[:], ", "), err)
	}
	return template, nil
}

// Family returns the template family name ("chatml", "llama3", ...).
func (t *ChatTemplate) Family() string { return t.family }

// SupportsThinking reports whether the template can render a thinking mode.
func (t *ChatTemplate) SupportsThinking() bool {
	if t == nil {
		return false
	}
	if t.noThinkingSwitch {
		return false
	}
	switch t.family {
	case "qwen3", "qwen35", "qwen38", "qwen4", "gemma4", "granite4", "nemotron-h", "lfm2moe", "lfm3":
		return true
	default:
		return false
	}
}

// ReasoningTags returns the markers that enclose a thinking block in this
// family's generated text, as llama-server's reasoning parser uses them to
// move thoughts into reasoning_content. ok is false for families whose
// output has no thinking block.
func (t *ChatTemplate) ReasoningTags() (open, close string, ok bool) {
	if t == nil {
		return "", "", false
	}
	switch t.family {
	case "qwen3", "qwen35", "qwen38", "qwen4", "granite4", "nemotron-h", "lfm2moe", "lfm3":
		return "<think>", "</think>", true
	default:
		return "", "", false
	}
}

// PreservedTokens returns the marker text this family's reply parsers read:
// its reasoning tags and, for families with tool calls, the tool-call
// markers. Like llama-server's preserved_tokens, a server that hides control
// tokens from replies must still print these, or reasoning extraction and
// [ParseToolCalls] lose their delimiters.
func (t *ChatTemplate) PreservedTokens() []string {
	var out []string
	if open, close, ok := t.ReasoningTags(); ok {
		out = append(out, open, close)
	}
	if t == nil {
		return out
	}
	if syntax, err := toolSyntax(t.family); err == nil {
		if syntax.gemma {
			out = append(out, "<|channel>", "<channel|>", gemmaToolOpen, gemmaToolClose, gemmaToolQuote)
		} else {
			out = append(out, qwenToolOpen, qwenToolClose)
		}
	}
	return out
}

// SpecialTokens returns the control markers this family's [ChatTemplate.Render] can emit
// — "<|im_start|>", "<|eot_id|>", "[INST]" and so on — in descending length order so
// longest-match wins where markers share a prefix.
//
// Reach for this when you must tokenize rendered output with a tokenizer that carries no
// special-token metadata of its own (a tiktoken rank file, a hand-built vocab); pass it
// and the tokenizer to [RegisterChatSpecials], which resolves each marker against the
// tokenizer's vocabulary. GGUF and tokenizer.json loaders already source their markers
// from file metadata, which is authoritative — prefer that over this list.
//
// This is a HARDCODED per-family list, and that is its limitation: it mirrors the markers
// the renderers in this file write, so a family whose real vocabulary names them
// differently (or adds tool-call markers this package does not render) is not covered.
// It is a fallback for the metadata-free case, not a vocabulary.
//
// Knowing a marker does not make it parsed. Only EncodeSpecial matches these; plain
// Encode still treats them as literal text, which is what keeps untrusted message
// content from forging conversation structure.
func (t *ChatTemplate) SpecialTokens() []string {
	var markers []string
	switch t.family {
	case "lfm2", "lfm2moe", "lfm3":
		markers = []string{"<|startoftext|>", "<|endoftext|>", "<|im_start|>", "<|im_end|>",
			"<|tool_list_start|>", "<|tool_list_end|>", "<|tool_call_start|>", "<|tool_call_end|>",
			"<|tool_response_start|>", "<|tool_response_end|>"}
		if t.family != "lfm2" {
			markers = append(markers, "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")
		}
	case "chatml":
		markers = []string{"<|im_start|>", "<|im_end|>"}
	case "qwen3", "qwen35", "qwen38", "qwen4":
		markers = []string{"<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"}
	case "nemotron":
		markers = []string{"<extra_id_0>", "<extra_id_1>"}
	case "nemotron-h":
		markers = []string{"<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<function=", "</function>", "<parameter=", "</parameter>", "<tools>", "</tools>"}
	case "granite4":
		markers = []string{"<|im_start|>", "<|im_end|>", "<think>", "</think>"}
	case "llama3":
		markers = []string{"<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"}
	case "gemma4":
		markers = []string{"<bos>", "<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|think|>"}
	case "gemma":
		markers = []string{"<bos>", "<start_of_turn>", "<end_of_turn>"}
	case "mistral":
		markers = []string{"<s>", "</s>", "[INST]", "[/INST]"}
	case "phi3":
		markers = []string{"<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<|endoftext|>"}
	case "phi4":
		markers = []string{"<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<|endoftext|>", "<|tool|>", "<|/tool|>"}
	case "granite":
		markers = []string{"<|start_of_role|>", "<|end_of_role|>", "<|end_of_text|>"}
	case "olmo2":
		markers = []string{"<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>"}
	case "deepseek":
		markers = []string{"<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"}
	case "zephyr":
		markers = []string{"<|system|>", "<|user|>", "<|assistant|>", "</s>"}
	case "hunyuan-dense":
		markers = []string{hyBOS, hyUser, hyAssistant, hyTurnEnd, hySystemEnd, hyNoGeneration}
	case "hunyuan-moe":
		markers = []string{hyMoEBOS, hyMoESystemEnd, hyMoEUserEnd, hyMoEEOS}
	}
	//perfscan:ignore PS3002,PS6009 sort of few marker strings; low trip count | tiny fixed marker slice; negligible
	sort.SliceStable(markers, func(i, j int) bool { return len(markers[i]) > len(markers[j]) })
	return markers
}

// Render formats the conversation exactly as the family's reference template would.
// Roles must be "system", "user" or "assistant"; Qwen3 and Nemotron-H templates also accept
// "tool". Families without a system role (gemma, mistral) fold a leading
// system message into the first user turn. Use [WithGenerationPrompt] to
// append the assistant opener and [WithoutBOS] to omit a template-rendered BOS.
func (t *ChatTemplate) Render(messages []ChatMessage, opts ...ChatRenderOption) (string, error) {
	var cfg chatRenderCfg
	for _, o := range opts {
		o(&cfg)
	}
	if cfg.continueFinal {
		return t.renderContinuation(messages, cfg)
	}
	return t.render(messages, cfg)
}

// renderContinuation renders the conversation with a marker after the last
// message's text and cuts the result there.
func (t *ChatTemplate) renderContinuation(messages []ChatMessage, cfg chatRenderCfg) (string, error) {
	n := len(messages)
	switch {
	case cfg.generationPrompt:
		return "", fmt.Errorf("nlp: ChatTemplate.Render: WithContinueFinalMessage conflicts with WithGenerationPrompt")
	case n == 0 || messages[n-1].Role != "assistant":
		return "", fmt.Errorf("nlp: ChatTemplate.Render: WithContinueFinalMessage needs a final assistant message")
	case len(messages[n-1].ToolCalls) > 0:
		return "", fmt.Errorf("nlp: ChatTemplate.Render: cannot continue an assistant message with tool calls")
	}
	for _, m := range messages {
		if strings.Contains(m.Content, continueMarker) || (m.ReasoningContent != nil && strings.Contains(*m.ReasoningContent, continueMarker)) {
			return "", fmt.Errorf("nlp: ChatTemplate.Render: message contains a NUL-delimited reserved marker")
		}
	}
	last := messages[n-1]
	if last.Content == "" && last.ReasoningContent != nil && *last.ReasoningContent != "" {
		last.ReasoningContent = new(*last.ReasoningContent + continueMarker)
	} else {
		last.Content += continueMarker
	}
	copied := append(messages[:n-1:n-1], last)
	cfg.continueFinal = false
	text, err := t.render(copied, cfg)
	if err != nil {
		return "", err
	}
	cut := strings.LastIndex(text, continueMarker)
	if cut < 0 {
		return "", fmt.Errorf("nlp: ChatTemplate.Render: the %s template does not render the final message's text", t.family)
	}
	return text[:cut], nil
}

func (t *ChatTemplate) render(messages []ChatMessage, cfg chatRenderCfg) (string, error) {
	switch t.family {
	case "qwen3", "qwen35", "qwen38":
		if t.noThinkingSwitch {
			cfg.thinking = nil
		}
		return renderQwenChat(messages, cfg, t.family)
	case "qwen4":
		return renderQwen4Chat(messages, cfg)
	case "gemma4":
		return renderGemma4Chat(messages, cfg)
	}
	for i, m := range messages {
		switch m.Role {
		case "user", "assistant":
		case "tool":
			if t.family != "nemotron-h" || i == 0 {
				return "", fmt.Errorf("nlp: ChatTemplate.Render: unexpected tool message at %d", i)
			}
		case "system":
			if i != 0 {
				return "", fmt.Errorf("nlp: ChatTemplate.Render: system message must be first (got position %d)", i)
			}
		default:
			return "", fmt.Errorf("nlp: ChatTemplate.Render: unknown role %q", m.Role)
		}
	}
	switch t.family {
	case "lfm2", "lfm2moe", "lfm3":
		if len(cfg.tools) > 0 {
			return "", fmt.Errorf("nlp: %s text renderer does not accept tool declarations", t.family)
		}
		if t.family == "lfm2" {
			return renderLFM2Chat(messages, cfg), nil
		}
		return renderLiquidThinkingChat(messages, cfg, t.family), nil
	case "chatml":
		return renderTurnStyle(messages, cfg, "", "<|im_start|>", "\n", "<|im_end|>\n", nil, false), nil
	case "llama3":
		return renderTurnStyle(messages, cfg, "<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>\n\n", "<|eot_id|>", nil, true), nil
	case "phi3":
		out := renderTurnStyle(messages, cfg, "", "<|", "|>\n", "<|end|>\n", nil, false)
		if !cfg.generationPrompt {
			out += "<|endoftext|>" // the reference template emits EOS instead of the opener
		}
		return out, nil
	case "phi4":
		if len(cfg.tools) > 0 {
			return "", fmt.Errorf("nlp: phi4 text renderer does not accept tool declarations")
		}
		out := renderTurnStyle(messages, cfg, "", "<|", "|>", "<|end|>", nil, false)
		if !cfg.generationPrompt && !t.omitPhi4EOS {
			out += "<|endoftext|>"
		}
		return out, nil
	case "nemotron":
		if len(cfg.tools) > 0 {
			return "", fmt.Errorf("nlp: nemotron text renderer does not accept tools")
		}
		var b strings.Builder
		b.WriteString("<extra_id_0>System")
		if len(messages) == 0 || messages[0].Role != "system" {
			b.WriteString("\n\n")
		}
		for _, m := range messages {
			if len(m.ToolCalls) != 0 {
				return "", fmt.Errorf("nlp: nemotron text renderer does not accept tool calls")
			}
			switch m.Role {
			case "system":
				b.WriteByte('\n')
			case "assistant":
				b.WriteString("<extra_id_1>Assistant\n")
			case "user":
				b.WriteString("<extra_id_1>User\n")
			}
			b.WriteString(qwenTrimSpace(m.Content))
			if m.Role == "system" {
				b.WriteByte('\n')
			}
			b.WriteByte('\n')
		}
		if cfg.generationPrompt {
			b.WriteString("<extra_id_1>Assistant\n")
		}
		return b.String(), nil
	case "granite4", "nemotron-h":
		return renderThinkingChatML(messages, cfg, t.family)
	case "gemma":
		msgs, err := foldSystem(messages, t.family)
		if err != nil {
			return "", err
		}
		for i, m := range msgs { // the reference template raises on non-alternating turns
			if (m.Role == "user") != (i%2 == 0) {
				return "", fmt.Errorf("nlp: ChatTemplate.Render: gemma requires alternating user/assistant turns (position %d is %q)", i, m.Role)
			}
		}
		return renderTurnStyle(msgs, cfg, "<bos>", "<start_of_turn>", "\n", "<end_of_turn>\n",
			map[string]string{"assistant": "model"}, true), nil
	case "mistral":
		return renderMistral(messages, cfg)
	case "granite":
		// IBM Granite 3.x instruct: <|start_of_role|>{role}<|end_of_role|>{content}<|end_of_text|>\n
		// per message (system role kept, no folding, no BOS in the template render), and the
		// generation prompt is the assistant role opener. Verified byte-exact against
		// ibm-granite/granite-3.0-2b-instruct's tokenizer.apply_chat_template.
		cfg.generationPrompt = cfg.generationPrompt && len(messages) != 0
		return renderTurnStyle(messages, cfg, "", "<|start_of_role|>", "<|end_of_role|>", "<|end_of_text|>\n", nil, false), nil
	case "hunyuan-dense", "hunyuan-moe":
		if len(cfg.tools) > 0 {
			return "", fmt.Errorf("nlp: %s renderer does not accept tool declarations", t.family)
		}
		if t.family == "hunyuan-dense" {
			return renderHunyuanDense(messages, cfg), nil
		}
		return renderHunyuanMoE(messages, cfg), nil
	case "olmo2":
		return renderOLMo2(messages, cfg), nil
	case "deepseek":
		return renderDeepSeek(messages, cfg), nil
	case "zephyr":
		// HuggingFaceH4 Zephyr (and StableLM-2-Zephyr class): uniform
		// <|role|>\n{content}</s>\n turns, generation prompt <|assistant|>\n —
		// phi3's shape with the </s> eos close and none of phi3's no-gen EOS quirk.
		// Verified byte-exact against HuggingFaceH4/zephyr-7b-beta's
		// tokenizer.apply_chat_template.
		cfg.generationPrompt = cfg.generationPrompt && len(messages) != 0
		return renderTurnStyle(messages, cfg, "", "<|", "|>\n", "</s>\n", nil, false), nil
	}
	return "", fmt.Errorf("nlp: ChatTemplate.Render: unknown family %q", t.family)
}

func renderLFM2Chat(messages []ChatMessage, cfg chatRenderCfg) string {
	if len(messages) > 0 && messages[0].Role == "system" && messages[0].Content == "" {
		messages = messages[1:]
	}
	clean := slices.Clone(messages)
	lastAssistant := true
	for i, message := range slices.Backward(clean) {
		if message.Role != "assistant" {
			continue
		}
		if lastAssistant {
			lastAssistant = false
			continue
		}
		if end := strings.LastIndex(message.Content, "</think>"); end >= 0 {
			clean[i].Content = strings.TrimSpace(message.Content[end+len("</think>"):])
		}
	}
	return renderTurnStyle(clean, cfg, "<|startoftext|>", "<|im_start|>", "\n", "<|im_end|>\n", nil, false)
}

func renderLiquidThinkingChat(messages []ChatMessage, cfg chatRenderCfg, family string) string {
	emptyHistory := family == "lfm3"
	if len(messages) > 0 && messages[0].Role == "system" && messages[0].Content == "" {
		messages = messages[1:]
	}
	lastUser := -1
	for i, message := range slices.Backward(messages) {
		if message.Role == "user" {
			lastUser = i
			break
		}
	}
	clean := slices.Clone(messages)
	for i, message := range clean {
		if message.Role != "assistant" {
			continue
		}
		content := message.Content
		if i <= lastUser {
			if end := strings.LastIndex(content, "</think>"); end >= 0 {
				content = strings.TrimSpace(content[end+len("</think>"):])
			}
			if emptyHistory {
				content = "<think></think>" + content
			}
		} else if message.ReasoningContent != nil && (emptyHistory || *message.ReasoningContent != "") {
			content = "<think>" + *message.ReasoningContent + "</think>" + content
		} else if emptyHistory && !strings.Contains(content, "</think>") {
			content = "<think></think>" + content
		}
		clean[i].Content = content
	}
	out := renderTurnStyle(clean, cfg, "<|startoftext|>", "<|im_start|>", "\n", "<|im_end|>\n", nil, false)
	if cfg.generationPrompt {
		if cfg.thinking == nil || *cfg.thinking {
			return out + "<think>"
		}
		return out + "<think></think>"
	}
	return out
}

const chatMLTurnEnd = "<|im_end|>\n"

func writeChatMLTurn(b *strings.Builder, role, content string) {
	b.WriteString("<|im_start|>")
	b.WriteString(role)
	b.WriteByte('\n')
	b.WriteString(content)
	b.WriteString(chatMLTurnEnd)
}

// renderTurnStyle covers the turn-wrapped families: bos + per message
// open+role+sep+content+close, plus the assistant opener as generation prompt.
// estChatSize is a capacity estimate for a rendered chat prompt: the total message
// content plus a fixed per-turn allowance for role tags and separators. Growing the
// strings.Builder once to this size skips the log(n) doubling reallocations; a rough
// over-estimate is fine (Grow only ensures a lower bound on capacity).
func estChatSize(messages []ChatMessage) int {
	n := 64 // BOS + trailing generation-prompt opener slack
	for _, m := range messages {
		n += len(m.Content) + len(m.Role) + 40
	}
	return n
}

// roleMap renames roles (gemma: assistant→model); trim strips content whitespace.
func renderTurnStyle(messages []ChatMessage, cfg chatRenderCfg, bos, open, sep, closeTok string, roleMap map[string]string, trim bool) string {
	var sb strings.Builder
	sb.Grow(estChatSize(messages))
	if !cfg.withoutBOS {
		sb.WriteString(bos)
	}
	gen := "assistant"
	for _, m := range messages {
		role := m.Role
		if r, ok := roleMap[role]; ok {
			role = r
		}
		content := m.Content
		if trim {
			content = strings.TrimSpace(content)
		}
		sb.WriteString(open)
		sb.WriteString(role)
		sb.WriteString(sep)
		sb.WriteString(content)
		sb.WriteString(closeTok)
	}
	if cfg.generationPrompt {
		if r, ok := roleMap[gen]; ok {
			gen = r
		}
		sb.WriteString(open)
		sb.WriteString(gen)
		sb.WriteString(sep)
	}
	return sb.String()
}

// renderMistral renders the [INST] style: "<s>[INST] u [/INST] a</s>[INST] u2 [/INST]".
// The trailing "[/INST]" after a user turn is itself the generation prompt.
func renderMistral(messages []ChatMessage, cfg chatRenderCfg) (string, error) {
	msgs, err := foldSystem(messages, "mistral")
	if err != nil {
		return "", err
	}
	var sb strings.Builder
	sb.Grow(estChatSize(messages))
	if !cfg.withoutBOS {
		sb.WriteString("<s>")
	}
	for i, m := range msgs {
		wantUser := i%2 == 0
		if (m.Role == "user") != wantUser {
			return "", fmt.Errorf("nlp: ChatTemplate.Render: mistral requires alternating user/assistant turns (position %d is %q)", i, m.Role)
		}
		if m.Role == "user" {
			sb.WriteString("[INST] ")
			sb.WriteString(m.Content)
			sb.WriteString(" [/INST]")
		} else {
			sb.WriteString(" ")
			sb.WriteString(m.Content)
			sb.WriteString("</s>")
		}
	}
	return sb.String(), nil
}

// renderOLMo2 renders the allenai OLMo-2 Instruct template: the bos string
// "<|endoftext|>" (suppressible with WithoutBOS), then per turn "<|role|>\n" +
// content, closed with "\n" for system/user but with the eos "<|endoftext|>"
// for assistant turns — and the LAST assistant turn drops the trailing newline
// (the template's loop.last branch). The generation prompt is "<|assistant|>\n".
// Verified byte-exact against allenai/OLMo-2-1124-7B-Instruct's
// tokenizer.apply_chat_template (transformers 5.14.1).
func renderOLMo2(messages []ChatMessage, cfg chatRenderCfg) string {
	var sb strings.Builder
	sb.Grow(estChatSize(messages))
	if !cfg.withoutBOS {
		sb.WriteString("<|endoftext|>")
	}
	for i, m := range messages {
		switch m.Role {
		case "system":
			sb.WriteString("<|system|>\n" + m.Content + "\n")
		case "user":
			sb.WriteString("<|user|>\n" + m.Content + "\n")
		case "assistant":
			sb.WriteString("<|assistant|>\n" + m.Content + "<|endoftext|>")
			if i != len(messages)-1 { // the last assistant turn omits the trailing newline
				sb.WriteString("\n")
			}
		}
	}
	if cfg.generationPrompt && len(messages) != 0 {
		sb.WriteString("<|assistant|>\n")
	}
	return sb.String()
}

// renderDeepSeek renders the DeepSeek-V2/V3 chat template (Vicuna-style): the bos
// string "<｜begin▁of▁sentence｜>" (suppressible with WithoutBOS), a leading system
// message as bare content + "\n\n", each user turn as "User: {content}\n\n" and each
// assistant turn as "Assistant: {content}" closed with the eos "<｜end▁of▁sentence｜>";
// the generation prompt is "Assistant:". The special-token names use the fullwidth
// vertical bar (U+FF5C) and SentencePiece underscore (U+2581), exactly as on disk.
// Verified byte-exact against deepseek-ai/DeepSeek-V2-Lite-Chat's
// tokenizer.apply_chat_template (transformers 5.14.1).
func renderDeepSeek(messages []ChatMessage, cfg chatRenderCfg) string {
	var sb strings.Builder
	sb.Grow(estChatSize(messages))
	if !cfg.withoutBOS {
		sb.WriteString("<｜begin▁of▁sentence｜>")
	}
	for _, m := range messages {
		switch m.Role {
		case "system":
			sb.WriteString(m.Content + "\n\n")
		case "user":
			sb.WriteString("User: " + m.Content + "\n\n")
		case "assistant":
			sb.WriteString("Assistant: " + m.Content + "<｜end▁of▁sentence｜>")
		}
	}
	if cfg.generationPrompt {
		sb.WriteString("Assistant:")
	}
	return sb.String()
}

// foldSystem merges a leading system message into the first user turn
// ("system\n\nuser") for families without a system role, and enforces that a user
// turn follows.
func foldSystem(messages []ChatMessage, family string) ([]ChatMessage, error) {
	if len(messages) == 0 || messages[0].Role != "system" {
		return messages, nil
	}
	if len(messages) < 2 || messages[1].Role != "user" {
		return nil, fmt.Errorf("nlp: ChatTemplate.Render: %s has no system role; a system message must be followed by a user turn to fold into", family)
	}
	out := append([]ChatMessage(nil), messages[1:]...)
	out[0].Content = messages[0].Content + "\n\n" + out[0].Content
	return out, nil
}

// Hunyuan control markers. The dense names use the fullwidth vertical bar (U+FF5C)
// and the SentencePiece underscore (U+2581), exactly as in the vocabulary.
const (
	hyBOS          = "<｜hy_begin▁of▁sentence｜>"
	hyUser         = "<｜hy_User｜>"
	hyAssistant    = "<｜hy_Assistant｜>"
	hyTurnEnd      = "<｜hy_place▁holder▁no▁2｜>" // closes an assistant turn; the GGUF EOS
	hySystemEnd    = "<｜hy_place▁holder▁no▁3｜>"
	hyNoGeneration = "<｜hy_place▁holder▁no▁8｜>" // ends a render without a generation prompt

	hyMoEBOS       = "<|startoftext|>"
	hyMoESystemEnd = "<|extra_4|>"
	hyMoEUserEnd   = "<|extra_0|>" // closes a user turn and opens the assistant reply
	hyMoEEOS       = "<|eos|>"
)

// renderHunyuanDense renders the Hunyuan dense template (Hy-MT 1.5–3 1.8B): the BOS
// string, an optional leading system prompt closed by placeholder 3, then
// <｜hy_User｜>{user} and <｜hy_Assistant｜>{assistant}<｜hy_place▁holder▁no▁2｜>.
// The generation prompt is <｜hy_Assistant｜>; without one the reference template
// ends with placeholder 8. Verified byte-exact against Jinja2 renders of the
// tencent/Hy-MT2-1.8B-GGUF and tencent/Hy-MT3-1.8B-GGUF templates.
func renderHunyuanDense(messages []ChatMessage, cfg chatRenderCfg) string {
	var sb strings.Builder
	sb.Grow(estChatSize(messages))
	if !cfg.withoutBOS {
		sb.WriteString(hyBOS)
	}
	if len(messages) > 0 && messages[0].Role == "system" {
		sb.WriteString(messages[0].Content)
		sb.WriteString(hySystemEnd)
		messages = messages[1:]
	}
	for _, m := range messages {
		if m.Role == "user" {
			sb.WriteString(hyUser)
			sb.WriteString(m.Content)
		} else {
			sb.WriteString(hyAssistant)
			sb.WriteString(m.Content)
			sb.WriteString(hyTurnEnd)
		}
	}
	if cfg.generationPrompt {
		sb.WriteString(hyAssistant)
	} else {
		sb.WriteString(hyNoGeneration)
	}
	return sb.String()
}

// renderHunyuanMoE renders the Hunyuan-A13B / Hunyuan-7B template (Hy-MT3-7B). A
// non-empty leading system prompt becomes <|startoftext|>{system}<|extra_4|>, and the
// user turn directly after it continues that head as {user}<|extra_0|>. Every other user
// turn is <|startoftext|>{user}<|extra_0|>, and assistant turns are {assistant}<|eos|>.
// <|extra_0|> already opens the reply, so the reference template has no separate
// generation prompt and WithGenerationPrompt adds nothing. An empty first message
// renders as nothing and makes the next user turn start a new head. WithoutBOS drops
// only a leading <|startoftext|>. Verified byte-exact against Jinja2 renders of the
// tencent/Hy-MT3-7B-GGUF template.
func renderHunyuanMoE(messages []ChatMessage, cfg chatRenderCfg) string {
	var sb strings.Builder
	sb.Grow(estChatSize(messages))
	hasHead := len(messages) == 0 || messages[0].Content != ""
	for i, m := range messages {
		switch m.Role {
		case "system": // Render admits a system message only at position 0
			if m.Content != "" {
				sb.WriteString(hyMoEBOS)
				sb.WriteString(m.Content)
				sb.WriteString(hyMoESystemEnd)
			}
		case "user":
			if i != 1 || !hasHead {
				sb.WriteString(hyMoEBOS)
			}
			sb.WriteString(m.Content)
			sb.WriteString(hyMoEUserEnd)
		case "assistant":
			sb.WriteString(m.Content)
			sb.WriteString(hyMoEEOS)
		}
	}
	out := sb.String()
	if cfg.withoutBOS {
		return strings.TrimPrefix(out, hyMoEBOS)
	}
	return out
}
