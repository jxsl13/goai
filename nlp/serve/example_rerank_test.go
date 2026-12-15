package serve_test

import (
	"context"
	"fmt"
	"net/http/httptest"
	"strings"

	"github.com/jxsl13/goai/nlp/serve"
)

// byteTokens tokenizes text as its bytes.
type byteTokens struct{}

func (byteTokens) Encode(s string) []int {
	out := make([]int, len(s))
	for i := range len(s) {
		out[i] = int(s[i])
	}
	return out
}
func (t byteTokens) EncodeSpecial(s string) []int   { return t.Encode(s) }
func (byteTokens) ContainsControlToken(string) bool { return false }
func (byteTokens) Decode(ids []int) string {
	b := make([]byte, len(ids))
	for i, id := range ids {
		b[i] = byte(id)
	}
	return string(b)
}

// countMatches scores a prompt by how often its document repeats the
// query's first letter; a real reranker returns its classifier's score.
type countMatches struct{}

func (countMatches) Embed(_ context.Context, prompts [][]int) ([][]float32, error) {
	scores := make([][]float32, len(prompts))
	for i, prompt := range prompts {
		text := byteTokens{}.Decode(prompt)
		query, document, _ := strings.Cut(strings.TrimPrefix(text, "Q:"), " D:")
		scores[i] = []float32{float32(strings.Count(document, query[:1]))}
	}
	return scores, nil
}

// ExampleReranking serves llama-server's /v1/rerank on top of an embedding
// engine that returns one score per prompt.
func ExampleReranking() {
	h, err := serve.New(serve.Config{
		Model: "ranker", Context: 64, Vocabulary: 256, Tokenizer: byteTokens{}, Embedder: countMatches{},
		Reranking: &serve.Reranking{Template: "Q:{query} D:{document}"},
	})
	if err != nil {
		panic(err)
	}
	body := `{"query":"apple","documents":["banana","avocado and apple"],"top_n":1}`
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/rerank", strings.NewReader(body)))
	fmt.Print(w.Body.String())
	// Output:
	// {"model":"ranker","object":"list","results":[{"index":1,"relevance_score":4}],"usage":{"prompt_tokens":43,"total_tokens":43}}
}
