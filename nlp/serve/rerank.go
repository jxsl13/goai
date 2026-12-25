package serve

import (
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"slices"
	"strings"
)

// Reranking configures llama-server's /rerank endpoints.
type Reranking struct {
	// Template is the model's rerank prompt, as GGUF
	// tokenizer.chat_template.rerank stores it: {query} and {document} are
	// replaced by the request's text and the result is tokenized with
	// control tokens. Without a template the prompt is BOS, query, EOS,
	// SEP, document, EOS, as llama-server builds it.
	Template string
	// EOS ends the query and the document in a prompt without a template.
	EOS int
	// SEP, when present, separates query and document in a prompt without
	// a template.
	SEP *int
	// AddEOS appends EOS to the query and the document in a prompt without
	// a template, as tokenizer.ggml.add_eos_token asks.
	AddEOS bool
}

type rerankRequest struct {
	Model      string            `json:"model"`
	Query      json.RawMessage   `json:"query"`
	Documents  []json.RawMessage `json:"documents"`
	Texts      []json.RawMessage `json:"texts"`
	TopN       *int              `json:"top_n"`
	ReturnText bool              `json:"return_text"`
}

type rerankResult struct {
	index int
	score float64
	text  string
}

// maxRerankTokens bounds the tokens of all prompts of one rerank request.
const maxRerankTokens = 1 << 20

func (s *server) rerank(w http.ResponseWriter, r *http.Request) {
	request, err := readJSONRequest[rerankRequest](w, r, s.textRequestBytes())
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	if _, named := s.loraModels[request.Model]; named || (request.Model != "" && !s.acceptsModel(request.Model)) {
		writeError(w, http.StatusNotFound, "model_not_found", "unknown model "+request.Model)
		return
	}
	// llama-server answers in TEI's format when the documents come as "texts".
	if request.Texts != nil && request.Documents != nil {
		writeError(w, http.StatusBadRequest, "invalid_request", "provide only one of documents or texts")
		return
	}
	tei := request.Texts != nil
	if len(request.Query) == 0 {
		writeError(w, http.StatusBadRequest, "invalid_request", `"query" must be provided`)
		return
	}
	query, ok := rerankText(request.Query)
	if !ok {
		writeError(w, http.StatusBadRequest, "invalid_request", "rerank input must be a string or an object with text")
		return
	}
	items := request.Documents
	if items == nil {
		items = request.Texts
	}
	if len(items) == 0 {
		writeError(w, http.StatusBadRequest, "invalid_request", `"documents" must be a non-empty array of strings or objects`)
		return
	}
	documents := make([]string, len(items))
	for i, item := range items {
		if documents[i], ok = rerankText(item); !ok {
			writeError(w, http.StatusBadRequest, "invalid_request", "rerank input must be a string or an object with text")
			return
		}
	}
	topN := len(documents)
	if request.TopN != nil {
		if *request.TopN < 0 {
			writeError(w, http.StatusBadRequest, "invalid_request", `"top_n" must be >= 0`)
			return
		}
		topN = *request.TopN
	}
	// llama-server parses control tokens in the query and the documents;
	// gollama refuses them, so a document cannot forge the prompt.
	if s.containsReservedMarker(query) || slices.ContainsFunc(documents, s.containsReservedMarker) {
		writeError(w, http.StatusBadRequest, "invalid_request", "rerank text must not contain control tokens")
		return
	}
	// Every prompt repeats the query, so a request within the body limit
	// could otherwise expand to gigabytes of tokens. Cap the sum, checked
	// while tokenizing, at as many tokens as the body limit has bytes.
	prompts := make([][]int, len(documents))
	total := 0
	for i, document := range documents {
		prompts[i] = s.rerankPrompt(query, document)
		if len(prompts[i]) == 0 || len(prompts[i]) > s.cfg.Context {
			writeError(w, http.StatusBadRequest, "invalid_request", "rerank prompt does not fit the context")
			return
		}
		if total += len(prompts[i]); total > maxRerankTokens {
			writeError(w, http.StatusBadRequest, "invalid_request",
				fmt.Sprintf("rerank prompts exceed %d tokens in total; send fewer documents or a shorter query", maxRerankTokens))
			return
		}
	}
	scores, err := s.cfg.Embedder.Embed(r.Context(), prompts)
	if err != nil {
		writeEngineError(w, err)
		return
	}
	if len(scores) != len(prompts) {
		writeError(w, http.StatusInternalServerError, "engine_error", "reranker returned the wrong number of scores")
		return
	}
	results := make([]rerankResult, len(scores))
	for i, score := range scores {
		if len(score) == 0 || math.IsNaN(float64(score[0])) || math.IsInf(float64(score[0]), 0) {
			writeError(w, http.StatusInternalServerError, "engine_error", "reranker returned an invalid score")
			return
		}
		results[i] = rerankResult{index: i, score: float64(score[0]), text: documents[i]}
	}
	slices.SortStableFunc(results, func(a, b rerankResult) int {
		switch {
		case a.score > b.score:
			return -1
		case a.score < b.score:
			return 1
		}
		return 0
	})
	results = results[:min(topN, len(results))]
	label := "relevance_score"
	if tei {
		label = "score"
	}
	out := make([]map[string]any, len(results))
	for i, result := range results {
		out[i] = map[string]any{"index": result.index, label: result.score}
		if tei && request.ReturnText {
			out[i]["text"] = result.text
		}
	}
	if tei {
		writeJSON(w, http.StatusOK, out)
		return
	}
	model := s.cfg.Model
	if request.Model != "" {
		model = request.Model
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"model":   model,
		"object":  "list",
		"usage":   map[string]int{"prompt_tokens": total, "total_tokens": total},
		"results": out,
	})
}

// rerankText reads a string, or an object whose "text" is a string or an
// array of strings, as llama-server's rerank inputs.
func rerankText(raw json.RawMessage) (string, bool) {
	if len(raw) == 0 {
		return "", false
	}
	if raw[0] == '{' {
		var item map[string]json.RawMessage
		if json.Unmarshal(raw, &item) != nil || len(item) != 1 {
			return "", false
		}
		raw = item["text"]
		if len(raw) == 0 {
			return "", false
		}
		if raw[0] == '[' {
			var parts []*string
			if json.Unmarshal(raw, &parts) != nil {
				return "", false
			}
			var joined strings.Builder
			for _, part := range parts {
				if part == nil {
					return "", false
				}
				joined.WriteString(*part)
			}
			return joined.String(), true
		}
	}
	var text string
	if raw[0] != '"' || json.Unmarshal(raw, &text) != nil {
		return "", false
	}
	return text, true
}

func (s *server) rerankPrompt(query, document string) []int {
	rr := *s.cfg.Reranking
	if rr.Template != "" {
		prompt := strings.NewReplacer("{query}", query, "{document}", document).Replace(rr.Template)
		return s.cfg.Tokenizer.EncodeSpecial(prompt)
	}
	var tokens []int
	if s.cfg.BOS != nil {
		tokens = append(tokens, *s.cfg.BOS)
	}
	tokens = append(tokens, s.cfg.Tokenizer.Encode(query)...)
	if rr.AddEOS {
		tokens = append(tokens, rr.EOS)
	}
	if rr.SEP != nil {
		tokens = append(tokens, *rr.SEP)
	}
	tokens = append(tokens, s.cfg.Tokenizer.Encode(document)...)
	if rr.AddEOS {
		tokens = append(tokens, rr.EOS)
	}
	return tokens
}
