package serve

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"slices"
	"strings"
	"testing"
)

type testEmbedder func(context.Context, [][]int) ([][]float32, error)

func (e testEmbedder) Embed(ctx context.Context, tokens [][]int) ([][]float32, error) {
	return e(ctx, tokens)
}

func TestEmbeddingsHTTP(t *testing.T) {
	bos := 1
	engine := testEmbedder(func(_ context.Context, input [][]int) ([][]float32, error) {
		out := make([][]float32, len(input))
		for i, tokens := range input {
			out[i] = []float32{float32(tokens[0]), float32(tokens[len(tokens)-1])}
		}
		return out, nil
	})
	handler, err := New(Config{Model: "embed", Context: 4, Vocabulary: 256, BOS: &bos,
		Tokenizer: bytesTokenizer{}, Embedder: engine, EmbeddingSuffix: []int{2}})
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		body  string
		code  int
		usage int
	}{
		{`{"input":"hi"}`, 200, 4},
		{`{"input":["a","hi"]}`, 200, 7},
		{`{"input":[4,5],"encoding_format":"base64"}`, 200, 2},
		{`{"input":[[4],[5,6]]}`, 200, 3},
		{`{"input":[4,null]}`, 400, 0},
		{`{"input":[]}`, 400, 0},
		{`{"input":"too long"}`, 400, 0},
		{`{"input":[256]}`, 400, 0},
		{`{"input":"ok","encoding_format":"hex"}`, 400, 0},
		{`{"input":"ok","model":"other"}`, 404, 0},
	} {
		rec := post(handler, "/v1/embeddings", tc.body)
		if rec.Code != tc.code {
			t.Fatalf("%s: HTTP %d: %s", tc.body, rec.Code, rec.Body.String())
		}
		if rec.Code != http.StatusOK {
			continue
		}
		var reply struct {
			Model string
			Data  []struct {
				Index     int
				Embedding json.RawMessage
			}
			Usage struct {
				Prompt int `json:"prompt_tokens"`
				Total  int `json:"total_tokens"`
			}
		}
		if err := json.Unmarshal(rec.Body.Bytes(), &reply); err != nil ||
			reply.Model != "embed" || reply.Usage.Prompt != tc.usage || reply.Usage.Total != tc.usage {
			t.Fatalf("%s: %v: %s", tc.body, err, rec.Body.String())
		}
		for i, item := range reply.Data {
			if item.Index != i {
				t.Fatalf("embedding index %d, want %d", item.Index, i)
			}
			if item.Embedding[0] == '"' {
				var value string
				if err := json.Unmarshal(item.Embedding, &value); err != nil {
					t.Fatal(err)
				}
				raw, err := base64.StdEncoding.DecodeString(value)
				if err != nil || len(raw) != 8 || math.Float32frombits(binary.LittleEndian.Uint32(raw)) != 4 ||
					math.Float32frombits(binary.LittleEndian.Uint32(raw[4:])) != 5 {
					t.Fatalf("wrong base64 float32 vector %v: %v", raw, err)
				}
			} else if tc.body == `{"input":"hi"}` {
				var got []float32
				if err := json.Unmarshal(item.Embedding, &got); err != nil || !slices.Equal(got, []float32{1, 2}) {
					t.Fatalf("wrong framing: %v, %v", got, err)
				}
			}
		}
	}
}

func ExampleEmbeddingEngine() {
	var engine EmbeddingEngine = testEmbedder(func(_ context.Context, input [][]int) ([][]float32, error) {
		out := make([][]float32, len(input))
		for i, tokens := range input {
			out[i] = []float32{float32(len(tokens))}
		}
		return out, nil
	})
	handler, err := New(Config{
		Model: "embed", Context: 16, Vocabulary: 256, Tokenizer: bytesTokenizer{}, Embedder: engine,
	})
	if err != nil {
		panic(err)
	}
	response := post(handler, "/v1/embeddings", `{"input":["three","four"]}`)
	fmt.Println(response.Body.String())
	// Output:
	// {"object":"list","model":"embed","data":[{"object":"embedding","index":0,"embedding":[5]},{"object":"embedding","index":1,"embedding":[4]}],"usage":{"prompt_tokens":9,"total_tokens":9}}
}

func TestNativeEmbeddings(t *testing.T) {
	engine := testEmbedder(func(_ context.Context, input [][]int) ([][]float32, error) {
		out := make([][]float32, len(input))
		for i, tokens := range input {
			out[i] = []float32{float32(tokens[0]), 0.5}
		}
		return out, nil
	})
	h, err := New(Config{Model: "embed", Context: 4, Vocabulary: 256, Tokenizer: bytesTokenizer{}, Embedder: engine})
	if err != nil {
		t.Fatal(err)
	}
	const one, two = `[{"index":0,"embedding":[[97,0.5]]}]`, `[{"index":0,"embedding":[[97,0.5]]},{"index":1,"embedding":[[98,0.5]]}]`
	const openAI = `{"object":"list","model":"embed","data":[{"object":"embedding","index":0,"embedding":[97,0.5]}],"usage":{"prompt_tokens":1,"total_tokens":1}}`
	for _, c := range []struct{ path, body, want string }{
		{"/embedding", `{"content":"a"}`, one},
		{"/embeddings", `{"content":["a","b"]}`, two},
		{"/embeddings", `{"input":"a"}`, one},
		{"/embeddings", `{"input":"a","content":"b"}`, one},
		{"/v1/embeddings", `{"content":"a"}`, one},
		{"/v1/embeddings", `{"input":"a"}`, openAI},
	} {
		w := post(h, c.path, c.body)
		if got := strings.TrimSpace(w.Body.String()); w.Code != http.StatusOK || got != c.want {
			t.Errorf("%s %s: %d %s, want %s", c.path, c.body, w.Code, got, c.want)
		}
	}
	if w := post(h, "/embedding", `{}`); w.Code != http.StatusBadRequest {
		t.Errorf("no input: %d %s", w.Code, w.Body)
	}
}
