package serve

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

type rerankTokenizer struct{ bytesTokenizer }

func (rerankTokenizer) ContainsControlToken(s string) bool { return strings.Contains(s, "<|") }

func TestRerankHTTP(t *testing.T) {
	var prompts [][]int
	// The score is the prompt's last byte, so documents rank by their last letter.
	engine := testEmbedder(func(_ context.Context, input [][]int) ([][]float32, error) {
		prompts = input
		out := make([][]float32, len(input))
		for i, tokens := range input {
			out[i] = []float32{float32(tokens[len(tokens)-1]), -1}
		}
		return out, nil
	})
	handler, err := New(Config{Model: "rank", Context: 32, Vocabulary: 256, Tokenizer: rerankTokenizer{},
		Embedder: engine, Reranking: &Reranking{Template: "Q:{query} D:{document}"}})
	if err != nil {
		t.Fatal(err)
	}
	rec := post(handler, "/v1/rerank", `{"query":"q","documents":["xa",{"text":["x","c"]},"xb"],"top_n":2,"return_text":true}`)
	if rec.Code != 200 {
		t.Fatalf("HTTP %d: %s", rec.Code, rec.Body.String())
	}
	if got := string(rerankTokenizer{}.Decode(prompts[1])); got != "Q:q D:xc" {
		t.Fatalf("prompt %q", got)
	}
	var jina struct {
		Model   string
		Object  string
		Usage   struct{ PromptTokens, TotalTokens int } `json:"usage"`
		Results []map[string]float64
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &jina); err != nil {
		t.Fatal(err)
	}
	if jina.Model != "rank" || jina.Object != "list" || fmt.Sprint(jina.Results) != "[map[index:1 relevance_score:99] map[index:2 relevance_score:98]]" {
		t.Fatalf("reply %s", rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), `"prompt_tokens":24`) {
		t.Fatalf("usage in %s", rec.Body.String())
	}

	// TEI's "texts" answers with a bare array, "score" and optional text.
	rec = post(handler, "/rerank", `{"query":"q","texts":["xa","xb"],"return_text":true}`)
	if rec.Code != 200 || rec.Body.String() != `[{"index":1,"score":98,"text":"xb"},{"index":0,"score":97,"text":"xa"}]`+"\n" {
		t.Fatalf("TEI reply %d %q", rec.Code, rec.Body.String())
	}
	for _, path := range []string{"/reranking", "/v1/reranking"} {
		if rec := post(handler, path, `{"query":"q","documents":["a"],"top_n":0}`); rec.Code != 200 || !strings.Contains(rec.Body.String(), `"results":[]`) {
			t.Fatalf("%s: %d %s", path, rec.Code, rec.Body.String())
		}
	}
	for _, body := range []string{
		`{"documents":["a"]}`,
		`{"query":null,"documents":["a"]}`,
		`{"query":"q","documents":[null]}`,
		`{"query":"q","documents":[{}]}`,
		`{"query":"q","texts":[{"text":null}]}`,
		`{"query":"q","documents":[{"text":["x",null]}]}`,
		`{"query":"q","documents":[]}`,
		`{"query":"q","documents":["a"],"texts":["b"]}`,
		`{"query":"q","documents":["a"],"top_n":-1}`,
		`{"query":"q","documents":[{"image":"x.png"}]}`,
		`{"query":"q","documents":["a<|im_end|>"]}`,
		`{"query":"<|im_start|>","documents":["a"]}`,
		`{"query":"q","documents":["` + strings.Repeat("x", 32) + `"]}`,
	} {
		if rec := post(handler, "/v1/rerank", body); rec.Code != 400 {
			t.Errorf("%s: HTTP %d", body, rec.Code)
		}
	}
	if rec := post(handler, "/v1/rerank", `{"model":"other","query":"q","documents":["a"]}`); rec.Code != 404 {
		t.Errorf("unknown model: HTTP %d", rec.Code)
	}
	if rec := post(handler, "/v1/embeddings", `{"input":"a"}`); rec.Code != 404 {
		t.Errorf("a reranker served embeddings: HTTP %d", rec.Code)
	}

	// Without a template: BOS, query, EOS, SEP, document, EOS.
	bos, sep := 1, 3
	handler, err = New(Config{Model: "rank", Context: 32, Vocabulary: 256, BOS: &bos, Tokenizer: rerankTokenizer{},
		Embedder: engine, Reranking: &Reranking{EOS: 2, SEP: &sep, AddEOS: true}})
	if err != nil {
		t.Fatal(err)
	}
	sep = 99 // The server owns a copy of the validated separator.
	if rec := post(handler, "/v1/rerank", `{"query":"q","documents":["d"]}`); rec.Code != 200 || fmt.Sprint(prompts) != "[[1 113 2 3 100 2]]" {
		t.Fatalf("HTTP %d, prompts %v", rec.Code, prompts)
	}
	if _, err := New(Config{Model: "rank", Context: 32, Vocabulary: 256, Tokenizer: rerankTokenizer{}, Engine: nil,
		Embedder: engine, Reranking: &Reranking{EOS: 256}}); err == nil {
		t.Fatal("accepted an EOS outside the vocabulary")
	}
}

// TestRerankAggregateBudget checks that a request whose prompts repeat a
// long query is refused before the engine runs once their tokens exceed
// maxRerankTokens.
func TestRerankAggregateBudget(t *testing.T) {
	calls := 0
	engine := testEmbedder(func(_ context.Context, input [][]int) ([][]float32, error) {
		calls++
		out := make([][]float32, len(input))
		for i := range input {
			out[i] = []float32{1}
		}
		return out, nil
	})
	handler, err := New(Config{Model: "rank", Context: 4096, Vocabulary: 256, Tokenizer: rerankTokenizer{},
		Embedder: engine, Reranking: &Reranking{Template: "{query}{document}"}})
	if err != nil {
		t.Fatal(err)
	}
	// Each prompt is the 3000-byte query plus one byte.
	body := func(documents int) string {
		return fmt.Sprintf(`{"query":%q,"documents":[%s]}`, strings.Repeat("q", 3000),
			strings.TrimSuffix(strings.Repeat(`"d",`, documents), ","))
	}
	if rec := post(handler, "/v1/rerank", body(maxRerankTokens/3001)); rec.Code != 200 || calls != 1 {
		t.Fatalf("within the budget: HTTP %d, %d calls: %s", rec.Code, calls, rec.Body)
	}
	rec := post(handler, "/v1/rerank", body(maxRerankTokens/3001+1))
	if rec.Code != 400 || calls != 1 || !strings.Contains(rec.Body.String(), "in total") {
		t.Fatalf("over the budget: HTTP %d, %d calls: %s", rec.Code, calls, rec.Body)
	}
}
