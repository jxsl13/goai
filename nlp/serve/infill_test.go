package serve

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/jxsl13/goai/nlp/gpu"
)

func infillHandler(t *testing.T, fim *FIMTokens, spm bool, seen *gpu.BatchRequest) http.Handler {
	t.Helper()
	bos := 1
	var mu sync.Mutex
	h, err := New(Config{
		Model: "coder", Context: 4096, Vocabulary: 305, EOS: []int{0}, BOS: &bos,
		Tokenizer: bytesTokenizer{}, FIM: fim, SPMInfill: spm, InfillBatch: 16,
		Engine: testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
			mu.Lock()
			defer mu.Unlock()
			*seen = req
			return &testStream{ids: bytesTokenizer{}.Encode("mid")}, nil
		}),
	})
	if err != nil {
		t.Fatal(err)
	}
	return h
}

func cat(parts ...any) []int {
	var out []int
	for _, p := range parts {
		switch v := p.(type) {
		case int:
			out = append(out, v)
		case string:
			out = append(out, bytesTokenizer{}.Encode(v)...)
		case []int:
			out = append(out, v...)
		default:
			panic("cat: unsupported part")
		}
	}
	return out
}

// The FIM prompt matches llama-server's format_prompt_infill: repository
// and file context, BOS, then the prefix's last 3/4 batch and the suffix's
// first tokens that fit the last quarter, in PSM or SPM order.
func TestInfillPrompt(t *testing.T) {
	const pre, suf, mid, rep, sep = 300, 301, 302, 303, 304
	body := `{"input_prefix":"abcdefghijklmnop","input_suffix":"XYZ","prompt":"p",
		"input_extra":[{"filename":"f","text":"t"}],"n_predict":3}`
	repo := cat(rep, "myproject\n", sep, "f\n", "t", sep, "filename\n")
	for _, c := range []struct {
		name string
		fim  FIMTokens
		spm  bool
		want []int
	}{
		{"psm", FIMTokens{pre, suf, mid, rep, sep}, false, cat(repo, 1, pre, "efghijklmnop", "p", suf, "X", mid)},
		{"spm", FIMTokens{pre, suf, mid, rep, sep}, true, cat(repo, 1, suf, "X", pre, "efghijklmnop", "p", mid)},
		{"no repo markers", FIMTokens{pre, suf, mid, -1, -1}, false, cat("\n\n--- snippet ---\n\n", "t", 1, pre, "efghijklmnop", "p", suf, "X", mid)},
	} {
		var seen gpu.BatchRequest
		w := post(infillHandler(t, &c.fim, c.spm, &seen), "/infill", body)
		if w.Code != http.StatusOK {
			t.Fatalf("%s: %d %s", c.name, w.Code, w.Body)
		}
		if !slices.Equal(seen.Prompt, c.want) {
			t.Errorf("%s: prompt\n%v\nwant\n%v", c.name, seen.Prompt, c.want)
		}
		if seen.MaxNew != 3 {
			t.Errorf("%s: n_predict gave %d tokens, want 3", c.name, seen.MaxNew)
		}
		var reply nativeCompletion
		if err := json.Unmarshal(w.Body.Bytes(), &reply); err != nil {
			t.Fatal(err)
		}
		if reply.Content != "mid" || !reply.Stop || reply.Evaluated != len(c.want) || reply.Predicted != 3 {
			t.Errorf("%s: reply %+v", c.name, reply)
		}
	}
}

func TestInfillMixedPrefixAndStream(t *testing.T) {
	var seen gpu.BatchRequest
	h := infillHandler(t, &FIMTokens{300, 301, 302, -1, -1}, false, &seen)
	w := post(h, "/infill", `{"input_prefix":["ab",7,"c"],"input_suffix":"","stream":true}`)
	if w.Code != http.StatusOK {
		t.Fatalf("%d %s", w.Code, w.Body)
	}
	want := cat(1, 300, "ab", 7, "c", 301, 302)
	if !slices.Equal(seen.Prompt, want) {
		t.Errorf("prompt %v, want %v", seen.Prompt, want)
	}
	var text strings.Builder
	var last nativeCompletion
	for _, line := range strings.Split(w.Body.String(), "\n") {
		data, ok := strings.CutPrefix(line, "data: ")
		if !ok {
			continue
		}
		if data == "[DONE]" {
			t.Fatal("/infill streams end without [DONE], like llama-server")
		}
		last = nativeCompletion{}
		if err := json.Unmarshal([]byte(data), &last); err != nil {
			t.Fatal(err)
		}
		text.WriteString(last.Content)
	}
	if text.String() != "mid" || !last.Stop || last.Predicted != 3 || last.Evaluated != len(want) {
		t.Errorf("stream %q, last %+v", text.String(), last)
	}
}

func TestInfillErrors(t *testing.T) {
	var seen gpu.BatchRequest
	fim := &FIMTokens{300, 301, 302, -1, -1}
	for _, c := range []struct {
		fim  *FIMTokens
		body string
		code int
		want string
	}{
		{nil, `{"input_prefix":"a","input_suffix":"b"}`, http.StatusNotImplemented, "Infill is not supported"},
		{fim, `{"input_suffix":"b"}`, http.StatusBadRequest, `"input_prefix" is required`},
		{fim, `{"input_prefix":"a"}`, http.StatusBadRequest, `"input_suffix" is required`},
		{fim, `{"input_prefix":"a","input_suffix":"b","prompt":[1]}`, http.StatusBadRequest, `"prompt" must be a string`},
		{fim, `{"input_prefix":null,"input_suffix":"b"}`, http.StatusBadRequest, `"input_prefix" must be a string or an array`},
		{fim, `{"input_prefix":["a",null],"input_suffix":"b"}`, http.StatusBadRequest, `"input_prefix" must be a string or an array`},
		{fim, `{"input_prefix":"a","input_suffix":[1,2,305]}`, http.StatusBadRequest, `outside the vocabulary`},
		{fim, `{"input_prefix":{},"input_suffix":"b"}`, http.StatusBadRequest, `"input_prefix" must be a string or an array`},
		{fim, `{"input_prefix":"a","input_suffix":"b","input_extra":[{"filename":"x"}]}`, http.StatusBadRequest, `needs a "text" string`},
		{fim, `{"input_prefix":"a","input_suffix":"b","n_predict":2,"max_tokens":2}`, http.StatusBadRequest, "only one of n_predict and max_tokens"},
		{fim, `{"input_prefix":"a","input_suffix":"b","samplers":["top_q"]}`, http.StatusBadRequest, "samplers: nlp: unknown sampler"},
	} {
		w := post(infillHandler(t, c.fim, false, &seen), "/infill", c.body)
		var reply errorResponse
		_ = json.Unmarshal(w.Body.Bytes(), &reply)
		if w.Code != c.code || !strings.Contains(reply.Error.Message, c.want) {
			t.Errorf("%s: %d %s, want %d %q", c.body, w.Code, w.Body, c.code, c.want)
		}
	}
}

func ExampleFIMTokens() {
	codec := bytesTokenizer{}
	var prompt []int
	handler, err := New(Config{
		Model: "coder", Context: 1024, Vocabulary: 260, Tokenizer: codec,
		FIM: &FIMTokens{Pre: 256, Suf: 257, Mid: 258, Rep: -1, Sep: -1},
		Engine: testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
			prompt = req.Prompt
			return &testStream{ids: codec.Encode("b + c")}, nil
		}),
	})
	if err != nil {
		panic(err)
	}
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/infill",
		strings.NewReader(`{"input_prefix":"a = ","input_suffix":"\n"}`)))
	var reply struct {
		Content string `json:"content"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &reply); err != nil {
		panic(err)
	}
	fmt.Println(prompt[0], codec.Decode(prompt[1:5]), prompt[5], prompt[7], reply.Content)
	// Output: 256 a =  257 258 b + c
}

func BenchmarkInfillRequest(b *testing.B) {
	var seen gpu.BatchRequest
	bos := 1
	h, err := New(Config{Model: "coder", Context: 4096, Vocabulary: 305, BOS: &bos, Tokenizer: bytesTokenizer{}, FIM: &FIMTokens{300, 301, 302, -1, -1},
		Engine: testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
			seen = req
			return &testStream{ids: []int{97}}, nil
		})})
	if err != nil {
		b.Fatal(err)
	}
	body := fmt.Sprintf(`{"input_prefix":"%s","input_suffix":"%s","n_predict":1}`, strings.Repeat("a", 1536), strings.Repeat("b", 510))
	b.ReportAllocs()
	for b.Loop() {
		w := post(h, "/infill", body)
		if w.Code != 200 || len(seen.Prompt) != 2050 {
			b.Fatalf("status %d prompt length %d", w.Code, len(seen.Prompt))
		}
	}
}

// Extra context is trimmed so the prompt leaves room for the output: the
// request's n_predict, and at least one token when the default budget is
// the rest of the context (Codex review on #2087).
func TestInfillExtraLeavesOutputRoom(t *testing.T) {
	var seen gpu.BatchRequest
	bos := 1
	h, err := New(Config{Model: "coder", Context: 4096, Vocabulary: 305, BOS: &bos, Tokenizer: bytesTokenizer{},
		FIM: &FIMTokens{300, 301, 302, -1, -1}, Generation: GenerationDefaults{MaxTokens: -1},
		Engine: testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
			seen = req
			return &testStream{ids: []int{97}}, nil
		})})
	if err != nil {
		t.Fatal(err)
	}
	prefix, suffix, extra := strings.Repeat("a", 1536), strings.Repeat("b", 510), strings.Repeat("c", 3000)
	for _, tc := range []struct {
		predict string
		want    int
	}{
		{"", 4095},                        // all but one token
		{`,"n_predict":500`, 1048 + 2050}, // context - batch - 2*500 extra tokens
		{`,"max_tokens":500`, 1048 + 2050},
	} {
		body := fmt.Sprintf(`{"input_prefix":"%s","input_suffix":"%s","input_extra":[{"text":"%s"}]%s}`, prefix, suffix, extra, tc.predict)
		if w := post(h, "/infill", body); w.Code != http.StatusOK {
			t.Fatalf("%q: status %d %s", tc.predict, w.Code, w.Body)
		}
		if len(seen.Prompt) != tc.want {
			t.Fatalf("%q: prompt length %d, want %d", tc.predict, len(seen.Prompt), tc.want)
		}
	}
}
