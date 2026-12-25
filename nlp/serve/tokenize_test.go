package serve

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// inspectTokenizer reads "<b>" as the control token 1 when asked to.
type inspectTokenizer struct{ bytesTokenizer }

func (t inspectTokenizer) EncodeSpecial(s string) []int {
	var ids []int
	for i, part := range strings.Split(s, "<b>") {
		if i > 0 {
			ids = append(ids, 1)
		}
		ids = append(ids, t.Encode(part)...)
	}
	return ids
}

func (inspectTokenizer) ContainsControlToken(s string) bool { return strings.Contains(s, "<b>") }

func (t inspectTokenizer) Decode(ids []int) string {
	return strings.ReplaceAll(t.bytesTokenizer.Decode(ids), "\x01", "<b>")
}

// TestPromptInspection covers the endpoints that report on prompts without
// generating from them.
func TestPromptInspection(t *testing.T) {
	tpl, err := nlp.NewChatTemplate("chatml")
	if err != nil {
		t.Fatal(err)
	}
	cfg := Config{Model: "m", Context: 16, Vocabulary: 256, BOS: new(1), Tokenizer: inspectTokenizer{}, Template: tpl,
		Engine: testEngine(func(context.Context, gpu.BatchRequest) (Stream, error) {
			t.Error("the engine was called")
			return nil, http.ErrAbortHandler
		}), Vision: &Vision{Engine: testImageEngine(nil), Start: "<VS>", End: "<VE>"}}
	h, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	const chat = `"messages":[{"role":"user","content":"hi"}]`
	const prompt = `<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n`
	for _, tc := range []struct {
		path, body string
		status     int
		want       string // the whole reply, or a part of an error
	}{
		{"/tokenize", `{}`, 200, `{"tokens":[]}`},
		{"/tokenize", `{"content":"A<b>"}`, 200, `{"tokens":[65,1]}`},
		{"/tokenize", `{"content":"A<b>","parse_special":false}`, 200, `{"tokens":[65,60,98,62]}`},
		{"/tokenize", `{"model":"m","content":"A","add_special":true}`, 200, `{"tokens":[1,65]}`},
		{"/tokenize", `{"content":["A",7],"add_special":true}`, 200, `{"tokens":[1,65,7]}`},
		{"/tokenize", `{"content":[7,"A"],"add_special":true}`, 200, `{"tokens":[7,65]}`},
		{"/tokenize", `{"content":[],"add_special":true}`, 200, `{"tokens":[]}`},
		{"/tokenize", `{"content":"Aä","with_pieces":true}`, 200, `{"tokens":[{"id":65,"piece":"A"},{"id":195,"piece":[195]},{"id":164,"piece":[164]}]}`},
		{"/tokenize", `{"content":[256]}`, 400, "outside the vocabulary"},
		{"/tokenize", `{"content":true}`, 400, "must be a string"},
		{"/tokenize", `{"model":"other","content":"A"}`, 404, "unavailable"},
		{"/detokenize", `{}`, 200, `{"content":""}`},
		{"/detokenize", `{"tokens":[1,65,195,164]}`, 200, `{"content":"\u003cb\u003eAä"}`},
		{"/detokenize", `{"tokens":[-1]}`, 400, "outside the vocabulary"},
		{"/detokenize", `{"tokens":[256]}`, 400, "outside the vocabulary"},
		{"/apply-template", `{` + chat + `}`, 200, `{"prompt":"` + strings.NewReplacer("<", `\u003c`, ">", `\u003e`).Replace(prompt) + `"}`},
		{"/apply-template", `{"messages":[{"role":"user","content":"<b>"}]}`, 400, "reserved template marker"},
		{"/apply-template", `{"messages":[]}`, 400, "nonempty messages"},
		{"/apply-template", `{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"http://127.0.0.1:1/x.png"}}]}]}`, 400, "only supported for generation"},
		// The prompt is longer than the context, which only matters for
		// generation. The count is 52 bytes and BOS.
		{"/v1/chat/completions/input_tokens", `{` + chat + `,"max_tokens":9}`, 200, `{"input_tokens":53,"object":"response.input_tokens"}`},
		{"/chat/completions/input_tokens", `{` + chat + `}`, 200, `{"input_tokens":53,"object":"response.input_tokens"}`},
		{"/chat/completions", `{"model":"m",` + chat + `}`, 400, "context length exceeded"},
	} {
		w := post(h, tc.path, tc.body)
		got := strings.TrimSpace(w.Body.String())
		if w.Code != tc.status || (tc.status == 200 && got != tc.want) || !strings.Contains(got, tc.want) {
			t.Errorf("%s %s: status %d %s, want %d %s", tc.path, tc.body, w.Code, got, tc.status, tc.want)
		}
	}
	for _, path := range []string{"/models", "/v1/models", "/health", "/v1/health"} {
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest(http.MethodGet, path, nil))
		if w.Code != 200 {
			t.Errorf("GET %s: status %d", path, w.Code)
		}
	}
}

// TestTokenizeEmbedding checks that an embedding model's closing tokens
// belong to its special tokens.
func TestTokenizeEmbedding(t *testing.T) {
	h, err := New(Config{Model: "m", Context: 16, Vocabulary: 256, BOS: new(1), EmbeddingSuffix: []int{2},
		Tokenizer: bytesTokenizer{}, Embedder: struct{ EmbeddingEngine }{}})
	if err != nil {
		t.Fatal(err)
	}
	if got := post(h, "/tokenize", `{"content":"A","add_special":true}`).Body.String(); got != "{\"tokens\":[1,65,2]}\n" {
		t.Errorf("tokens %s", got)
	}
	if code := post(h, "/apply-template", `{}`).Code; code != http.StatusNotFound {
		t.Errorf("apply-template status %d, want 404", code)
	}
}

type bosTokenizer struct{ inspectTokenizer }

func (t bosTokenizer) Decode(ids []int) string {
	return strings.ReplaceAll(t.bytesTokenizer.Decode(ids), "\x01", "<bos>")
}

// TestApplyTemplateLeavesOutBOS checks that a template's own BOS is not in the
// text, because tokenizing that text adds one.
func TestApplyTemplateLeavesOutBOS(t *testing.T) {
	tpl, err := nlp.NewChatTemplate("gemma")
	if err != nil {
		t.Fatal(err)
	}
	h, err := New(Config{Model: "m", Context: 16, Vocabulary: 256, BOS: new(1), Tokenizer: bosTokenizer{}, Template: tpl, Engine: testEngine(nil)})
	if err != nil {
		t.Fatal(err)
	}
	got := post(h, "/apply-template", `{"messages":[{"role":"user","content":"hi"}]}`).Body.String()
	if !strings.HasPrefix(got, `{"prompt":"\u003cstart_of_turn\u003euser`) {
		t.Errorf("prompt %s", got)
	}
}
