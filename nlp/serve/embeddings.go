package serve

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
)

type embeddingRequest struct {
	Model          string          `json:"model"`
	Input          json.RawMessage `json:"input"`
	Content        json.RawMessage `json:"content"` // llama-server's name for input
	EncodingFormat string          `json:"encoding_format"`
	User           string          `json:"user"`
}

type embeddingItem struct {
	Object    string `json:"object"`
	Index     int    `json:"index"`
	Embedding any    `json:"embedding"`
}

// nativeEmbedding is one item of llama-server's own embeddings reply, which
// is a bare array. Pooling leaves a single vector.
type nativeEmbedding struct {
	Index     int          `json:"index"`
	Embedding [1][]float32 `json:"embedding"`
}

// embed serves OpenAI's embeddings or, if native, those of llama-server. As
// there, a request with content instead of input always gets the native reply.
func (s *server) embed(w http.ResponseWriter, r *http.Request, native bool) {
	request, err := readJSONRequest[embeddingRequest](w, r, s.textRequestBytes())
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	if _, named := s.loraModels[request.Model]; named || (request.Model != "" && !s.acceptsModel(request.Model)) {
		writeError(w, http.StatusNotFound, "model_not_found", "unknown model "+request.Model)
		return
	}
	switch request.EncodingFormat {
	case "", "float", "base64":
	default:
		writeError(w, http.StatusBadRequest, "invalid_encoding_format", "encoding_format must be float or base64")
		return
	}
	if len(request.Input) == 0 && len(request.Content) != 0 {
		request.Input, native = request.Content, true
	}
	inputs, total, err := s.embeddingInputs(request.Input)
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_input", err.Error())
		return
	}
	vectors, err := s.cfg.Embedder.Embed(r.Context(), inputs)
	if err != nil {
		writeEngineError(w, err)
		return
	}
	if len(vectors) != len(inputs) {
		writeError(w, http.StatusInternalServerError, "engine_error", "embedding engine returned the wrong number of vectors")
		return
	}
	items := make([]embeddingItem, len(vectors))
	natives := make([]nativeEmbedding, len(vectors))
	for i, vector := range vectors {
		if len(vector) == 0 || len(vector) != len(vectors[0]) {
			writeError(w, http.StatusInternalServerError, "engine_error", "embedding engine returned inconsistent vector dimensions")
			return
		}
		for _, x := range vector {
			if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
				writeError(w, http.StatusInternalServerError, "engine_error", "embedding engine returned a nonfinite vector")
				return
			}
		}
		natives[i] = nativeEmbedding{Index: i, Embedding: [1][]float32{vector}}
		var payload any = vector
		if request.EncodingFormat == "base64" {
			data := make([]byte, len(vector)*4)
			for j, x := range vector {
				binary.LittleEndian.PutUint32(data[j*4:], math.Float32bits(x))
			}
			payload = base64.StdEncoding.EncodeToString(data)
		}
		items[i] = embeddingItem{Object: "embedding", Index: i, Embedding: payload}
	}
	if native {
		writeJSON(w, http.StatusOK, natives)
		return
	}
	type usage struct {
		PromptTokens int `json:"prompt_tokens"`
		TotalTokens  int `json:"total_tokens"`
	}
	writeJSON(w, http.StatusOK, struct {
		Object string          `json:"object"`
		Model  string          `json:"model"`
		Data   []embeddingItem `json:"data"`
		Usage  usage           `json:"usage"`
	}{"list", s.cfg.Model, items, usage{total, total}})
}

func (s *server) embeddingInputs(raw json.RawMessage) ([][]int, int, error) {
	var values []json.RawMessage
	switch {
	case len(raw) > 0 && raw[0] == '"':
		values = []json.RawMessage{raw}
	case len(raw) > 0 && raw[0] == '[' && json.Unmarshal(raw, &values) == nil:
		if len(values) > 0 && len(values[0]) > 0 && (values[0][0] == '-' || ('0' <= values[0][0] && values[0][0] <= '9')) {
			values = []json.RawMessage{raw}
		}
	default:
		return nil, 0, fmt.Errorf("input must be a string, token array, or array of inputs")
	}
	if len(values) == 0 {
		return nil, 0, fmt.Errorf("input is empty")
	}
	inputs := make([][]int, 0, len(values))
	total := 0
	for i, value := range values {
		var tokens []int
		if len(value) > 0 && value[0] == '"' {
			var text string
			if err := json.Unmarshal(value, &text); err != nil || text == "" {
				return nil, 0, fmt.Errorf("input %d must be nonempty text", i)
			}
			tokens = s.cfg.Tokenizer.Encode(text)
			if s.cfg.BOS != nil {
				tokens = append([]int{*s.cfg.BOS}, tokens...)
			}
			tokens = append(tokens, s.cfg.EmbeddingSuffix...)
		} else {
			var ids []json.RawMessage
			if err := json.Unmarshal(value, &ids); err != nil {
				return nil, 0, fmt.Errorf("input %d must be text or token IDs", i)
			}
			tokens = make([]int, len(ids))
			for j, id := range ids {
				if len(id) == 0 || id[0] == 'n' || json.Unmarshal(id, &tokens[j]) != nil {
					return nil, 0, fmt.Errorf("input %d token %d must be an integer", i, j)
				}
			}
		}
		if len(tokens) == 0 || len(tokens) > s.cfg.Context {
			return nil, 0, fmt.Errorf("input %d has %d tokens, want 1 to %d", i, len(tokens), s.cfg.Context)
		}
		for _, token := range tokens {
			if token < 0 || token >= s.cfg.Vocabulary {
				return nil, 0, fmt.Errorf("input %d token %d is outside vocabulary", i, token)
			}
		}
		total += len(tokens)
		inputs = append(inputs, tokens)
	}
	return inputs, total, nil
}
