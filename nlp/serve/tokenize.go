package serve

import (
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/jxsl13/goai/nlp"
)

type tokenizeRequest struct {
	Model        string          `json:"model"`
	Content      json.RawMessage `json:"content"`
	AddSpecial   bool            `json:"add_special"`
	ParseSpecial *bool           `json:"parse_special"`
	WithPieces   bool            `json:"with_pieces"`
}

// tokenWithPiece is one entry of a with_pieces reply. Piece is a string, or an
// array of bytes when the token's text is not valid UTF-8.
type tokenWithPiece struct {
	ID    int `json:"id"`
	Piece any `json:"piece"`
}

// tokenize serves llama-server's POST /tokenize. The reply only reports token
// IDs, so parsing control tokens in the text, llama-server's default, gives
// the text no authority over a model.
func (s *server) tokenize(w http.ResponseWriter, r *http.Request) {
	req, err := readJSONRequest[tokenizeRequest](w, r, s.textRequestBytes())
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_body", err.Error())
		return
	}
	if !s.servesModel(w, req.Model) {
		return
	}
	tokens := []int{}
	if len(req.Content) != 0 {
		encode := s.cfg.Tokenizer.EncodeSpecial
		if req.ParseSpecial != nil && !*req.ParseSpecial {
			encode = s.cfg.Tokenizer.Encode
		}
		ids, err := s.mixedTokens(req.Content, "content", encode)
		if err != nil {
			writeError(w, http.StatusBadRequest, "invalid_request", err.Error())
			return
		}
		// Token IDs at the start are taken as they are.
		if req.AddSpecial && startsWithText(req.Content) {
			if s.cfg.BOS != nil {
				tokens = append(tokens, *s.cfg.BOS)
			}
			ids = append(ids, s.cfg.EmbeddingSuffix...)
		}
		tokens = append(tokens, ids...)
	}
	if !req.WithPieces {
		writeJSON(w, http.StatusOK, map[string][]int{"tokens": tokens})
		return
	}
	pieces := make([]tokenWithPiece, len(tokens))
	for i, id := range tokens {
		text := s.rawPiece(id)
		pieces[i] = tokenWithPiece{ID: id, Piece: text}
		if !utf8.ValidString(text) {
			pieces[i].Piece = tokenBytes(text)
		}
	}
	writeJSON(w, http.StatusOK, map[string][]tokenWithPiece{"tokens": pieces})
}

// startsWithText reports whether a mixed prompt is a string or an array whose
// first element is one.
func startsWithText(raw json.RawMessage) bool {
	var parts []json.RawMessage
	if json.Unmarshal(raw, &parts) == nil {
		return len(parts) != 0 && parts[0][0] == '"'
	}
	return true
}

// rawPiece is the text of one token, with the leading space that some
// tokenizers drop at the start of a decode.
func (s *server) rawPiece(id int) string {
	switch s.cfg.Tokenizer.(type) {
	case *nlp.SPM, *nlp.Unigram:
		first := s.cfg.Tokenizer.Decode([]int{id})
		return strings.TrimPrefix(s.cfg.Tokenizer.Decode([]int{id, id}), first)
	}
	return s.cfg.Tokenizer.Decode([]int{id})
}

// detokenize serves llama-server's POST /detokenize. The text joins the
// tokens' pieces, control tokens included.
func (s *server) detokenize(w http.ResponseWriter, r *http.Request) {
	req, err := readJSONRequest[struct {
		Model  string `json:"model"`
		Tokens []int  `json:"tokens"`
	}](w, r, s.textRequestBytes())
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_body", err.Error())
		return
	}
	if !s.servesModel(w, req.Model) {
		return
	}
	var text strings.Builder
	for _, id := range req.Tokens {
		if id < 0 || id >= s.cfg.Vocabulary {
			writeError(w, http.StatusBadRequest, "invalid_request", fmt.Sprintf("token %d is outside the vocabulary", id))
			return
		}
		text.WriteString(s.rawPiece(id))
	}
	writeJSON(w, http.StatusOK, map[string]string{"content": text.String()})
}

// applyTemplate serves llama-server's POST /apply-template: the prompt a chat
// request would generate from, as text.
func (s *server) applyTemplate(w http.ResponseWriter, r *http.Request) {
	if _, text, ok := s.renderOnly(w, r); ok {
		writeJSON(w, http.StatusOK, map[string]string{"prompt": text})
	}
}

// countChatTokens serves llama-server's POST
// /v1/chat/completions/input_tokens: the prompt length of a chat request.
func (s *server) countChatTokens(w http.ResponseWriter, r *http.Request) {
	if tokens, _, ok := s.renderOnly(w, r); ok {
		writeTokenCount(w, len(tokens))
	}
}

func writeTokenCount(w http.ResponseWriter, n int) {
	writeJSON(w, http.StatusOK, struct {
		InputTokens int    `json:"input_tokens"`
		Object      string `json:"object"`
	}{n, "response.input_tokens"})
}

// renderOnly renders the chat request in r without generating from it. After
// a failure it has written the error and returns false.
func (s *server) renderOnly(w http.ResponseWriter, r *http.Request) ([]int, string, bool) {
	req, err := readJSONRequest[completionRequest](w, r, s.textRequestBytes())
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_body", err.Error())
		return nil, "", false
	}
	if !s.servesModel(w, req.Model) {
		return nil, "", false
	}
	tokens, text, err := s.chatTokens(r, req)
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request", err.Error())
		return nil, "", false
	}
	return tokens, text, true
}

// chatTokens returns the prompt of a text chat request.
func (s *server) chatTokens(r *http.Request, req completionRequest) ([]int, string, error) {
	for _, m := range req.Messages {
		// The projector decides how many tokens an image or recording takes.
		if _, part, err := s.messageContent(m.Content); err == nil && part != nil {
			return nil, "", fmt.Errorf("prompts with images or audio are only supported for generation")
		}
	}
	tokens, _, text, _, err := s.renderChat(r.Context(), req, &promptHints{})
	if err != nil {
		return nil, "", err
	}
	if bos := s.cfg.BOS; bos != nil {
		if len(tokens) == 0 || tokens[0] != *bos {
			tokens = slices.Insert(tokens, 0, *bos)
		}
		// Tokenizing a prompt adds BOS, so the text leaves it out.
		text = strings.TrimPrefix(text, s.cfg.Tokenizer.Decode([]int{*bos}))
	}
	return tokens, text, nil
}

// servesModel checks the optional model name of a request that generates
// nothing. After a failure it has written the error.
func (s *server) servesModel(w http.ResponseWriter, name string) bool {
	if _, lora := s.loraModels[name]; name == "" || lora || s.acceptsModel(name) {
		return true
	}
	writeError(w, http.StatusNotFound, "model_not_found", fmt.Sprintf("model %q is unavailable", name))
	return false
}
