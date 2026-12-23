// Command qwentooltrace compares usage in mini-SWE-agent tool-call traces with
// Qwen3.5 prompts rendered with and without the most recent reasoning field.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

// The function schema sent by mini-SWE-agent v2.4.6's LitellmModel.
const bashTool = `{"type":"function","function":{"name":"bash","description":"Execute a bash command","parameters":{"type":"object","properties":{"command":{"type":"string","description":"The bash command to execute"}},"required":["command"]}}}`

type message struct {
	Role      string
	Content   string
	Reasoning *string `json:"reasoning_content"`
	Calls     []struct {
		Function struct {
			Name      string
			Arguments json.RawMessage
		}
	} `json:"tool_calls"`
	Extra struct {
		Timestamp *float64
		Response  *struct {
			Usage struct {
				Prompt int `json:"prompt_tokens"`
			}
			Choices []struct {
				Finish string `json:"finish_reason"`
				Reply  struct {
					Reasoning *string `json:"reasoning_content"`
				} `json:"message"`
			}
		}
	}
}

func (m message) chat() (nlp.ChatMessage, error) {
	out := nlp.ChatMessage{Role: m.Role, Content: m.Content, ReasoningContent: m.Reasoning}
	for _, call := range m.Calls {
		f := call.Function
		if f.Name != "bash" {
			return out, fmt.Errorf("unsupported tool %q", f.Name)
		}
		args := f.Arguments
		if len(args) > 0 && args[0] == '"' {
			var object string
			if err := json.Unmarshal(args, &object); err != nil {
				return out, err
			}
			args = json.RawMessage(object)
		}
		out.ToolCalls = append(out.ToolCalls, nlp.ChatToolCall{Name: f.Name, Arguments: args})
	}
	return out, nil
}

type observation struct {
	Trace             string   `json:"trace"`
	Turn              int      `json:"turn"`
	PriorRecorded     int      `json:"prior_recorded"`
	PriorRendered     int      `json:"prior_rendered"`
	NextRecorded      int      `json:"next_recorded"`
	NextRetained      int      `json:"next_retained"`
	NextOmitted       int      `json:"next_omitted"`
	ReturnedThought   bool     `json:"returned_thought_matches_saved"`
	SharedPriorTokens int      `json:"shared_prior_tokens"`
	KnownPrefixTokens int      `json:"known_prefix_tokens"`
	AnswerBodyTokens  int      `json:"omitted_prompt_answer_body_tokens"`
	ToolSeconds       *float64 `json:"tool_seconds,omitempty"`
}

type replay struct {
	template *nlp.ChatTemplate
	tokenize func(string) []int
}

func (r replay) prompt(history []nlp.ChatMessage, generate bool) (string, error) {
	opts := []nlp.ChatRenderOption{nlp.WithThinking(true), nlp.WithChatTools(json.RawMessage(bashTool))}
	if generate {
		opts = append(opts, nlp.WithGenerationPrompt())
	}
	return r.template.Render(history, opts...)
}

func common(a, b []int) int {
	for i := range min(len(a), len(b)) {
		if a[i] != b[i] {
			return i
		}
	}
	return min(len(a), len(b))
}

func (r replay) measure(history []nlp.ChatMessage, first, next int, result *observation) error {
	prior, err := r.prompt(history[:first], true)
	if err != nil {
		return err
	}
	priorIDs := r.tokenize(prior)
	result.PriorRendered = len(priorIDs)
	kept, err := r.prompt(history[:next], true)
	if err != nil {
		return err
	}
	result.NextRetained = len(r.tokenize(kept))

	// Earlier assistant turns in this replay already omit their reasoning.
	// Change only this turn between the two next-prompt comparisons.
	reasoning := history[first].ReasoningContent
	history[first].ReasoningContent = new("")
	defer func() { history[first].ReasoningContent = reasoning }()
	omitted, err := r.prompt(history[:next], true)
	if err != nil {
		return err
	}
	ids := r.tokenize(omitted)
	result.NextOmitted = len(ids)
	result.SharedPriorTokens = common(priorIDs, ids)
	known, err := r.prompt(history[:first+1], false)
	if err != nil {
		return err
	}
	bodyEnd, ok := strings.CutSuffix(known, "<|im_end|>\n")
	if !ok || !strings.HasPrefix(omitted, known) || !strings.HasSuffix(prior, "<think>\n") {
		return fmt.Errorf("unexpected Qwen3.5 tool-turn boundary")
	}
	result.KnownPrefixTokens = common(r.tokenize(known), ids)
	start := prior + "\n</think>"
	if !strings.HasPrefix(bodyEnd, start) {
		return fmt.Errorf("omitted turn does not start with the empty thinking block")
	}
	// Count only IDs stable under appending the real tool result. Cutting
	// at a byte boundary can otherwise include a token that BPE merges.
	result.AnswerBodyTokens = common(r.tokenize(bodyEnd), ids) - common(r.tokenize(start), ids)
	return nil
}

func (r replay) session(in io.Reader, trace string, limit int, enc *json.Encoder) error {
	var input struct{ Messages []message }
	if err := json.NewDecoder(in).Decode(&input); err != nil {
		return err
	}
	history := make([]nlp.ChatMessage, 0)
	prev, turn := -1, 0
	onlyTools := false
	for i, m := range input.Messages {
		switch m.Role {
		case "assistant":
			if prev >= 0 {
				last := input.Messages[prev]
				a, b := last.Extra.Response, m.Extra.Response
				if onlyTools && i > prev+1 && len(last.Calls) > 0 && a != nil && b != nil &&
					a.Usage.Prompt > 0 && b.Usage.Prompt > 0 && len(a.Choices) == 1 && a.Choices[0].Finish == "tool_calls" {
					o := observation{Trace: trace, Turn: turn, PriorRecorded: a.Usage.Prompt, NextRecorded: b.Usage.Prompt}
					saved, returned := last.Reasoning, a.Choices[0].Reply.Reasoning
					o.ReturnedThought = saved != nil && strings.TrimSpace(*saved) != "" && returned != nil && *returned == *saved
					if beg, end := last.Extra.Timestamp, input.Messages[i-1].Extra.Timestamp; beg != nil && end != nil && *end >= *beg {
						seconds := *end - *beg
						o.ToolSeconds = &seconds
					}
					if err := r.measure(history, prev, i, &o); err != nil {
						return fmt.Errorf("turn %d: %w", turn, err)
					}
					if err := enc.Encode(o); err != nil {
						return err
					}
				}
				history[prev].ReasoningContent = new("")
				turn++
				if turn == limit {
					return nil
				}
			}
			prev, onlyTools = i, true
		case "system", "user":
			onlyTools = false
		case "tool":
		case "exit":
			return nil
		default:
			return fmt.Errorf("unexpected role %q at message %d", m.Role, i)
		}
		item, err := m.chat()
		if err != nil {
			return err
		}
		history = append(history, item)
	}
	return nil
}

func run() error {
	model := flag.String("model", "", "Qwen3.5 GGUF used for its tokenizer and chat template")
	limit := flag.Int("limit", 24, "maximum adjacent assistant-turn pairs per session")
	flag.Parse()
	if *model == "" || *limit < 1 || flag.NArg() == 0 {
		return fmt.Errorf("usage: qwentooltrace -model model.gguf [-limit 24] trace.json ... (use - for stdin)")
	}
	raw, err := gguf.OpenRawModel(*model, gguf.LoadMmap)
	if err != nil {
		return err
	}
	defer raw.Close()
	tok, err := nlp.BPEFromGGUF(raw.Metadata)
	if err != nil {
		return err
	}
	tpl, err := nlp.ChatTemplateFromGGUF(raw.Metadata)
	if err != nil {
		return err
	}
	if tpl.Family() != "qwen35" {
		return fmt.Errorf("expected Qwen3.5 template, found %q", tpl.Family())
	}
	r := replay{template: tpl, tokenize: tok.EncodeSpecial}
	enc := json.NewEncoder(os.Stdout)
	for _, name := range flag.Args() {
		if name == "-" {
			err = r.session(os.Stdin, name, *limit, enc)
		} else {
			f, openErr := os.Open(name)
			if openErr != nil {
				return openErr
			}
			err = r.session(f, filepath.Base(name), *limit, enc)
			f.Close()
		}
		if err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
	}
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
