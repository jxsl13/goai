package serve

import (
	"encoding/json"
	"fmt"
	"net/http"
)

// FIMTokens are a model's fill-in-the-middle markers. /infill needs Pre, Suf
// and Mid. Rep and Sep, when not negative, add the repository and file
// markers of repository-level FIM; a negative value means the model has none.
type FIMTokens struct {
	Pre int // marks the code before the cursor
	Suf int // marks the code after the cursor
	Mid int // ends the prompt; the model writes the middle after it
	Rep int // starts the repository name, or negative
	Sep int // starts each context file, or negative
}

// infillRequest is llama-server's /infill body: completion settings plus the
// code before and after the cursor and optional context files.
type infillRequest struct {
	nativeRequest
	InputPrefix json.RawMessage `json:"input_prefix"`
	InputSuffix json.RawMessage `json:"input_suffix"`
	InputExtra  []infillChunk   `json:"input_extra"`
}

type infillChunk struct {
	Text     *string `json:"text"`
	Filename *string `json:"filename"`
	// Time is when an editor plugin saw the text. It has no effect.
	Time json.RawMessage `json:"time"`
}

// infill serves llama-server's /infill: it builds the model's FIM prompt
// from the code around the cursor and completes it like /completion.
func (s *server) infill(w http.ResponseWriter, r *http.Request) {
	req, err := readJSONRequest[infillRequest](w, r, s.textRequestBytes())
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_body", err.Error())
		return
	}
	if s.cfg.FIM == nil {
		writeError(w, http.StatusNotImplemented, "not_supported", "Infill is not supported by this model: it has no fill-in-the-middle tokens")
		return
	}
	var prompt []int
	if err = s.normalizeNative(&req.nativeRequest); err == nil {
		prompt, err = s.infillPrompt(req)
	}
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	s.respondNative(w, r, req.nativeRequest, [][]int{prompt})
}

// infillPrompt tokenizes an /infill request into llama-server's FIM prompt.
func (s *server) infillPrompt(req infillRequest) ([]int, error) {
	if req.InputPrefix == nil {
		return nil, fmt.Errorf(`"input_prefix" is required`)
	}
	if req.InputSuffix == nil {
		return nil, fmt.Errorf(`"input_suffix" is required`)
	}
	prefix, err := s.mixedTokens(req.InputPrefix, "input_prefix", s.cfg.Tokenizer.Encode)
	if err != nil {
		return nil, err
	}
	suffix, err := s.mixedTokens(req.InputSuffix, "input_suffix", s.cfg.Tokenizer.Encode)
	if err != nil {
		return nil, err
	}
	var prompt []int
	if len(req.Prompt) != 0 && string(req.Prompt) != "null" {
		var text string
		if json.Unmarshal(req.Prompt, &text) != nil {
			return nil, fmt.Errorf(`"prompt" must be a string`)
		}
		prompt = s.cfg.Tokenizer.EncodeSpecial(text)
	}
	extra := make([]infillFile, len(req.InputExtra))
	for i, chunk := range req.InputExtra {
		if chunk.Text == nil {
			return nil, fmt.Errorf(`each "input_extra" chunk needs a "text" string`)
		}
		extra[i] = infillFile{name: "tmp", text: *chunk.Text}
		if chunk.Filename != nil {
			extra[i].name = *chunk.Filename
		}
	}
	batch := s.cfg.InfillBatch
	if batch <= 0 {
		batch = 2048
	}
	// The output budget the extra context leaves room for: the request's,
	// else the server default; "the rest of the context" (-1) reserves none.
	predict := s.cfg.Generation.MaxTokens
	if req.MaxTokens != nil {
		predict = *req.MaxTokens
	}
	tokens := buildInfillPrompt(*s.cfg.FIM, s.cfg.BOS, s.cfg.Tokenizer.Encode, infillParts{
		prefix: prefix, suffix: suffix, prompt: prompt, extra: extra,
		batch: batch, predict: max(0, predict), context: s.cfg.Context, spm: s.cfg.SPMInfill,
	})
	return tokens, nil
}

// mixedTokens reads llama-server's mixed prompt: a string, or an array of
// strings and token IDs. encode tokenizes the text.
func (s *server) mixedTokens(raw json.RawMessage, field string, encode func(string) []int) ([]int, error) {
	var text string
	if len(raw) > 0 && raw[0] == '"' && json.Unmarshal(raw, &text) == nil {
		return encode(text), nil
	}
	var parts []json.RawMessage
	if len(raw) == 0 || raw[0] != '[' || json.Unmarshal(raw, &parts) != nil {
		return nil, fmt.Errorf("%q must be a string or an array of strings and token IDs", field)
	}
	var tokens []int
	for _, part := range parts {
		var id int
		switch {
		case part[0] == '"' && json.Unmarshal(part, &text) == nil:
			tokens = append(tokens, encode(text)...)
		case part[0] >= '0' && part[0] <= '9' && json.Unmarshal(part, &id) == nil:
			if id >= s.cfg.Vocabulary {
				return nil, fmt.Errorf("%q token %d is outside the vocabulary", field, id)
			}
			tokens = append(tokens, id)
		default:
			return nil, fmt.Errorf("%q must be a string or an array of strings and token IDs", field)
		}
	}
	return tokens, nil
}

type infillFile struct{ name, text string }

type infillParts struct {
	prefix, suffix, prompt  []int
	extra                   []infillFile
	batch, predict, context int
	spm                     bool
}

// buildInfillPrompt lays out a FIM prompt as llama-server's
// format_prompt_infill does: repository and file context first, then the
// prefix (its last 3/4 of a batch) and suffix (what fits the last quarter)
// around the cursor, prefix first or, with spm, suffix first.
func buildInfillPrompt(f FIMTokens, bos *int, encode func(string) []int, p infillParts) []int {
	var extra []int
	if f.Rep >= 0 {
		extra = append(append(extra, f.Rep), encode("myproject\n")...)
	}
	for _, file := range p.extra {
		if f.Sep >= 0 {
			extra = append(append(extra, f.Sep), encode(file.name+"\n")...)
		} else {
			extra = append(extra, encode("\n\n--- snippet ---\n\n")...)
		}
		extra = append(extra, encode(file.text)...)
	}
	if f.Sep >= 0 {
		extra = append(append(extra, f.Sep), encode("filename\n")...)
	}

	prefixTake := min(len(p.prefix), 3*(p.batch/4))
	suffixTake := min(len(p.suffix), max(0, p.batch/4-(2+len(p.prompt))))
	extraTake := min(max(0, p.context-p.batch-2*p.predict), len(extra))
	// Unlike llama-server, never take so much extra context that the prompt
	// leaves no room for a generated token.
	fixed := prefixTake + suffixTake + len(p.prompt) + 3
	if bos != nil {
		fixed++
	}
	extraTake = min(extraTake, max(0, p.context-1-fixed))

	// Append into one buffer even for long editor prefixes.
	out := make([]int, 0, extraTake+prefixTake+suffixTake+len(p.prompt)+4)
	out = append(out, extra[len(extra)-extraTake:]...)
	if bos != nil {
		out = append(out, *bos)
	}
	appendSuffix := func() {
		out = append(out, f.Suf)
		out = append(out, p.suffix[:suffixTake]...)
	}
	if p.spm {
		appendSuffix()
	}
	out = append(out, f.Pre)
	out = append(out, p.prefix[len(p.prefix)-prefixTake:]...)
	out = append(out, p.prompt...)
	if !p.spm {
		appendSuffix()
	}
	return append(out, f.Mid)
}
