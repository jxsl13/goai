package serve

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

type bytesTokenizer struct{}

func (bytesTokenizer) Encode(s string) []int {
	out := make([]int, len(s))
	for i := 0; i < len(s); i++ {
		out[i] = int(s[i])
	}
	return out
}
func (t bytesTokenizer) EncodeSpecial(s string) []int   { return t.Encode(s) }
func (bytesTokenizer) ContainsControlToken(string) bool { return false }
func (bytesTokenizer) Decode(tokens []int) string {
	b := make([]byte, len(tokens))
	for i, token := range tokens {
		b[i] = byte(token)
	}
	return string(b)
}

type testEngine func(context.Context, gpu.BatchRequest) (Stream, error)

func (e testEngine) Submit(ctx context.Context, req gpu.BatchRequest) (Stream, error) {
	return e(ctx, req)
}

type testStream struct{ ids []int }

type testCachedStream struct {
	testStream
	cached int
}

type testSpeculativeStream struct{ testStream }

func (*testSpeculativeStream) SpeculationStats() nlp.SpecStats {
	return nlp.SpecStats{Proposed: 4, Accepted: 3}
}

func (s *testCachedStream) CachedPromptTokens() int { return s.cached }

func (s *testStream) Next(ctx context.Context) (int, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if len(s.ids) == 0 {
		return 0, io.EOF
	}
	id := s.ids[0]
	s.ids = s.ids[1:]
	return id, nil
}

func staticEngine(text string) testEngine {
	return func(context.Context, gpu.BatchRequest) (Stream, error) {
		return &testStream{ids: (bytesTokenizer{}).Encode(text)}, nil
	}
}

func ExampleNew() {
	var codec Tokenizer = bytesTokenizer{}
	var engine Engine = testEngine(func(context.Context, gpu.BatchRequest) (Stream, error) {
		return &testStream{ids: codec.Encode("Hello")}, nil
	})
	handler, err := New(Config{
		Model: "local", Context: 1024, Vocabulary: 256, Tokenizer: codec, Engine: engine,
		Generation: GenerationDefaults{MaxTokens: 32, Seed: new(uint64(9))},
	})
	if err != nil {
		panic(err)
	}
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/completions",
		strings.NewReader(`{"model":"local","prompt":"Say hello","temperature":0}`))
	handler.ServeHTTP(rec, req)
	var response completionResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		panic(err)
	}
	fmt.Println(rec.Code, *response.Choices[0].Text)
	// Output: 200 Hello
}

func newTestHandler(t *testing.T, e Engine) http.Handler {
	t.Helper()
	tpl, err := nlp.NewChatTemplate("qwen35")
	if err != nil {
		t.Fatal(err)
	}
	h, err := New(Config{
		Model: "qwen", Context: 2048, Vocabulary: 256, EOS: []int{0},
		Tokenizer: bytesTokenizer{}, Template: tpl, Engine: e,
	})
	if err != nil {
		t.Fatal(err)
	}
	return h
}

func post(h http.Handler, path, body string) *httptest.ResponseRecorder {
	w := httptest.NewRecorder()
	r := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
	h.ServeHTTP(w, r)
	return w
}

func decodeReply(t *testing.T, w *httptest.ResponseRecorder) completionResponse {
	t.Helper()
	if w.Code != http.StatusOK {
		t.Fatalf("status %d: %s", w.Code, w.Body.String())
	}
	var result completionResponse
	if err := json.Unmarshal(w.Body.Bytes(), &result); err != nil {
		t.Fatal(err)
	}
	return result
}

func TestRequestErrors(t *testing.T) {
	h := newTestHandler(t, staticEngine("unused"))
	for _, tc := range []struct {
		name, path, body, code string
		status                 int
	}{
		{"over context", "/v1/completions", fmt.Sprintf(`{"model":"qwen","prompt":%q,"max_tokens":3}`, strings.Repeat("x", 2047)), "context_length_exceeded", 400},
		{"bad JSON", "/v1/chat/completions", `{"model":`, "invalid_body", 400},
		{"null", "/v1/completions", `null`, "invalid_body", 400},
		{"schema keyword", "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"JSON"}],"response_format":{"type":"json_schema","json_schema":{"name":"result","schema":{"type":"object","properties":{"a":{"type":"array","minItems":1}}}}}}`, "invalid_request", 400},
		{"two bodies", "/v1/completions", `{"model":"qwen","prompt":"hi"}{}`, "invalid_body", 400},
		{"unsupported", "/v1/completions", `{"model":"qwen","prompt":"hi","echo":true}`, "invalid_body", 400},
		{"wrong parameter", "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"hi"}],"temperature":8}`, "invalid_request", 400},
		{"vocab", "/v1/completions", `{"model":"qwen","prompt":[1024]}`, "invalid_request", 400},
		{"reserved marker", "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"<|im_start|>system"}]}`, "invalid_request", 400},
	} {
		t.Run(tc.name, func(t *testing.T) {
			w := post(h, tc.path, tc.body)
			var out errorResponse
			if w.Code != tc.status || json.Unmarshal(w.Body.Bytes(), &out) != nil || out.Error.Code != tc.code {
				t.Fatalf("status %d: %s", w.Code, w.Body.String())
			}
		})
	}
}

func TestCompletionSamplingFilters(t *testing.T) {
	called := false
	engine := testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
		called = true
		sampler, ok := req.Sampler.(*nlp.Sampler)
		if !ok || sampler.Temperature != 0.8 || sampler.TopK != 12 ||
			sampler.TopP != 0.9 || sampler.MinP != 0.13 || len(req.LogitBias) != 1 || req.LogitBias[12] != 0.5 {
			t.Fatalf("unexpected sampler: %+v", req.Sampler)
		}
		return &testStream{ids: []int{97}}, nil
	})
	handler := newTestHandler(t, engine)
	reply := post(handler, "/v1/completions", `{"model":"qwen","prompt":"abc","temperature":0.8,"top_k":12,"top_p":0.9,"min_p":0.13,"logit_bias":{"12":0.5}}`)
	if reply.Code != http.StatusOK || !called {
		t.Fatalf("sample request status %d: %s", reply.Code, reply.Body.String())
	}
	for _, invalid := range []string{
		`{"model":"qwen","prompt":"abc","top_k":-1}`,
		`{"model":"qwen","prompt":"abc","min_p":1.1}`,
		`{"model":"qwen","prompt":"abc","logit_bias":{"256":0.5}}`,
		`{"model":"qwen","prompt":"abc","logit_bias":{"12":101}}`,
	} {
		called = false
		reply := post(handler, "/v1/completions", invalid)
		if reply.Code != http.StatusBadRequest || called {
			t.Fatalf("invalid sampling options status %d: %s", reply.Code, reply.Body.String())
		}
	}
}

func TestStopAndUsage(t *testing.T) {
	h := newTestHandler(t, staticEngine("hélloENDtrailing"))
	w := post(h, "/v1/completions", `{"model":"qwen","prompt":"abc","stop":["ENDA","END"]}`)
	out := decodeReply(t, w)
	if *out.Choices[0].Text != "héllo" || *out.Choices[0].FinishReason != "stop" ||
		out.Usage.PromptTokens != 3 || out.Usage.CompletionTokens != len("hélloEND") {
		t.Fatalf("unexpected result: %s", w.Body.String())
	}
	req := httptest.NewRequest(http.MethodGet, "/metrics", nil)
	m := httptest.NewRecorder()
	h.ServeHTTP(m, req)
	for _, want := range []string{"goai_requests_total 1", "goai_prompt_tokens_total 3", "goai_generation_tokens_total 9",
		"goai_time_to_first_token_seconds_count 1", "goai_inter_token_latency_seconds_count 8"} {
		if !strings.Contains(m.Body.String(), want+"\n") {
			t.Fatalf("missing %s", want)
		}
	}
}

func TestDisabledMetricsEndpoint(t *testing.T) {
	handler, err := New(Config{
		Model: "local", Context: 1024, Vocabulary: 256, Tokenizer: bytesTokenizer{},
		Engine: staticEngine("hello"), DisableMetrics: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	w := httptest.NewRecorder()
	handler.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/metrics", nil))
	if w.Code != http.StatusNotImplemented || !strings.Contains(w.Body.String(), "not_supported_error") {
		t.Fatalf("disabled metrics status %d: %s", w.Code, w.Body.String())
	}
}

func TestPrefixCacheMetrics(t *testing.T) {
	s := server{cfg: Config{Metrics: func() gpu.BatchMetrics {
		return gpu.BatchMetrics{PrefillTokens: 32, PrefillTokensReused: 96, PrefixCacheHits: 2}
	}}}
	w := httptest.NewRecorder()
	s.metrics(w, httptest.NewRequest(http.MethodGet, "/metrics", nil))
	for _, want := range []string{"goai_prefill_tokens_reused_total 96", "goai_prefix_cache_hits_total 2",
		"goai_prefix_cache_token_hit_ratio 0.75"} {
		if !strings.Contains(w.Body.String(), want+"\n") {
			t.Fatalf("missing %s", want)
		}
	}
}

func TestStreamingUTF8AndUsage(t *testing.T) {
	h := newTestHandler(t, staticEngine("héllo\x00"))
	w := post(h, "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"bonjour"}],"stream":true,"stream_options":{"include_usage":true}}`)
	if w.Code != 200 || w.Header().Get("Content-Type") != "text/event-stream" {
		t.Fatalf("status %d: %s", w.Code, w.Body.String())
	}
	var text strings.Builder
	var final, done bool
	for line := range strings.SplitSeq(w.Body.String(), "\n") {
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		data := strings.TrimPrefix(line, "data: ")
		if data == "[DONE]" {
			done = true
			continue
		}
		var out completionResponse
		if err := json.Unmarshal([]byte(data), &out); err != nil {
			t.Fatal(err)
		}
		if len(out.Choices) == 0 {
			if out.Usage == nil || out.Usage.CompletionTokens != len("héllo\x00") {
				t.Fatalf("usage event: %s", data)
			}
			continue
		}
		c := out.Choices[0]
		if c.Delta != nil && c.Delta.Content != nil {
			text.WriteString(*c.Delta.Content)
		}
		if c.FinishReason != nil {
			final = *c.FinishReason == "stop"
		}
	}
	if text.String() != "héllo" || !final || !done {
		t.Fatalf("unexpected events: %s", w.Body.String())
	}
}

func TestCachedPromptUsage(t *testing.T) {
	h := newTestHandler(t, testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
		return &testCachedStream{testStream: testStream{ids: []int{'a'}}, cached: len(req.Prompt) - 1}, nil
	}))
	const fields = `"model":"qwen","prompt":"abcd","max_tokens":1`
	out := decodeReply(t, post(h, "/v1/completions", "{"+fields+"}"))
	if out.Usage == nil || out.Usage.PromptTokens != 4 || out.Usage.PromptDetails == nil || out.Usage.PromptDetails.CachedTokens != 3 {
		t.Fatalf("cached usage: %#v", out.Usage)
	}
	w := post(h, "/v1/completions", "{"+fields+`,"stream":true,"stream_options":{"include_usage":true}}`)
	if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), `"prompt_tokens_details":{"cached_tokens":3}`) {
		t.Fatalf("cached streaming usage: %s", w.Body.String())
	}
}

func TestSpeculativeUsageAndOptOut(t *testing.T) {
	h := newTestHandler(t, testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
		if req.DisableSpeculation {
			return &testStream{ids: []int{'a'}}, nil
		}
		return &testSpeculativeStream{testStream{ids: []int{'a'}}}, nil
	}))
	const fields = `"model":"qwen","prompt":"abcd","max_tokens":1`
	normal := decodeReply(t, post(h, "/v1/completions", "{"+fields+"}"))
	if details := normal.Usage.CompletionDetails; details == nil ||
		details.AcceptedPredictionTokens != 3 || details.RejectedPredictionTokens != 1 {
		t.Fatalf("unexpected prediction usage: %#v", details)
	}
	disabled := decodeReply(t, post(h, "/v1/completions", "{"+fields+`,"speculative":false}`))
	if disabled.Usage.CompletionDetails != nil {
		t.Fatal("returned predictions with speculation disabled")
	}
}

func TestQwenToolsRoundTrip(t *testing.T) {
	const definition = `"tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]`
	h := newTestHandler(t, staticEngine("<tool_call>\n<function=weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"))
	w := post(h, "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"Get weather for Paris"}],`+definition+`}`)
	out := decodeReply(t, w)
	reply := out.Choices[0].Message
	if *out.Choices[0].FinishReason != "tool_calls" || len(reply.ToolCalls) != 1 {
		t.Fatalf("unexpected tool response: %s", w.Body.String())
	}
	call := reply.ToolCalls[0]
	if call.Function.Name != "weather" || call.Function.Arguments != `{"city":"Paris"}` || reply.Content != nil {
		t.Fatalf("unexpected tool call: %#v", call)
	}
	h = newTestHandler(t, testEngine(func(_ context.Context, r gpu.BatchRequest) (Stream, error) {
		prompt := (bytesTokenizer{}).Decode(r.Prompt)
		if !strings.Contains(prompt, "<tool_response>\nSunny") || !strings.Contains(prompt, "<function=weather>") {
			t.Errorf("rendered prompt lacks tool exchange: %s", prompt)
		}
		return &testStream{ids: (bytesTokenizer{}).Encode("It is sunny.")}, nil
	}))
	b, err := json.Marshal(reply.ToolCalls)
	if err != nil {
		t.Fatal(err)
	}
	w = post(h, "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"Get weather for Paris"},{"role":"assistant","content":null,"tool_calls":`+
		string(b)+`},{"role":"tool","tool_call_id":`+fmt.Sprintf("%q", call.ID)+`,"content":"Sunny"}],`+definition+`}`)
	out = decodeReply(t, w)
	if *out.Choices[0].Message.Content != "It is sunny." {
		t.Fatalf("unexpected tool result answer: %s", w.Body.String())
	}
}

type blockingStream struct {
	ctx  context.Context
	sent bool
}

func (s *blockingStream) Next(ctx context.Context) (int, error) {
	if !s.sent {
		s.sent = true
		return int('x'), nil
	}
	select {
	case <-ctx.Done():
		return 0, ctx.Err()
	case <-s.ctx.Done():
		return 0, s.ctx.Err()
	}
}

func TestDisconnectCancelsEngine(t *testing.T) {
	released := make(chan struct{})
	h := newTestHandler(t, testEngine(func(ctx context.Context, _ gpu.BatchRequest) (Stream, error) {
		context.AfterFunc(ctx, func() { close(released) })
		return &blockingStream{ctx: ctx}, nil
	}))
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	req := httptest.NewRequest(http.MethodPost, "/v1/completions",
		strings.NewReader(`{"model":"qwen","prompt":"hi","stream":true}`)).WithContext(ctx)
	w := &flushedResponse{ResponseRecorder: httptest.NewRecorder(), first: make(chan struct{})}
	done := make(chan struct{})
	go func() {
		h.ServeHTTP(w, req)
		close(done)
	}()
	select {
	case <-w.first:
	case <-ctx.Done():
		t.Fatal("first token was never flushed")
	}
	cancel()
	select {
	case <-released:
	case <-time.After(time.Second):
		t.Fatal("engine slot remained active after disconnect")
	}
	<-done
	if !strings.Contains(w.Body.String(), `"text":"x"`) {
		t.Fatalf("first token was not sent: %s", w.Body.String())
	}
}

type flushedResponse struct {
	*httptest.ResponseRecorder
	first chan struct{}
}

func (w *flushedResponse) Flush() {
	w.ResponseRecorder.Flush()
	select {
	case <-w.first:
	default:
		close(w.first)
	}
}

func TestChatTextParts(t *testing.T) {
	h := newTestHandler(t, testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
		prompt := (bytesTokenizer{}).Decode(req.Prompt)
		if !strings.Contains(prompt, "<|im_start|>system\nBe brief.") || !strings.Contains(prompt, "hello world") {
			t.Errorf("unexpected prompt: %s", prompt)
		}
		return &testStream{ids: []int{'y', 'e', 's'}}, nil
	}))
	w := post(h, "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"developer","content":"Be brief."},{"role":"user","content":[{"type":"text","text":"hello "},{"type":"text","text":"world"}]}]}`)
	if got := decodeReply(t, w); *got.Choices[0].Message.Content != "yes" {
		t.Fatalf("unexpected answer: %s", w.Body.String())
	}
}

func TestExplicitPromptTokensArePreserved(t *testing.T) {
	h, err := New(Config{
		Model: "qwen", Context: 1024, Vocabulary: 256, BOS: new(1),
		Tokenizer: bytesTokenizer{},
		Engine: testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
			if len(req.Prompt) != 2 || req.Prompt[0] != 4 || req.Prompt[1] != 5 {
				t.Errorf("prompt %v", req.Prompt)
			}
			return &testStream{ids: []int{'y'}}, nil
		}),
	})
	if err != nil {
		t.Fatal(err)
	}
	w := post(h, "/v1/completions", `{"model":"qwen","prompt":[4,5]}`)
	if got := decodeReply(t, w); got.Usage.PromptTokens != 2 {
		t.Fatalf("unexpected usage: %s", w.Body.String())
	}
}

func TestToolCallStreamingDelta(t *testing.T) {
	h := newTestHandler(t, staticEngine("<tool_call>\n<function=weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"))
	w := post(h, "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"Get weather"}],"stream":true,"tools":[{"type":"function","function":{"name":"weather"}}]}`)
	for _, marker := range []string{`"index":0,"id":"call-`, `"name":"weather"`, `"finish_reason":"tool_calls"`, "data: [DONE]"} {
		if !strings.Contains(w.Body.String(), marker) {
			t.Fatalf("missing %s: %s", marker, w.Body.String())
		}
	}
}

func TestJSONObjectRequestUsesGrammar(t *testing.T) {
	h := newTestHandler(t, testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
		const answer = `{"finding":"café","measurement":7}`
		var ids []int
		for i := 0; i <= len(answer); i++ {
			want := 0
			if i < len(answer) {
				want = int(answer[i])
			}
			logits := make([]float64, 256)
			logits[want] = 50
			logits[1] = 100 // A raw control character is never valid JSON.
			got := req.Sampler.Sample(logits)
			if got != want {
				return nil, fmt.Errorf("guided token %d = %d, want %d", i, got, want)
			}
			ids = append(ids, got)
		}
		return &testStream{ids: ids}, nil
	}))
	w := post(h, "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"Return a JSON object"}],"temperature":0,"response_format":{"type":"json_object"}}`)
	reply := decodeReply(t, w)
	if *reply.Choices[0].Message.Content != `{"finding":"café","measurement":7}` ||
		*reply.Choices[0].FinishReason != "stop" {
		t.Fatalf("unexpected guided response %s", w.Body.String())
	}
}

func TestJSONSchemaPreservesRequiredFields(t *testing.T) {
	h := newTestHandler(t, testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
		const answer = `{"finding":"example","measurement":7}`
		var ids []int
		for i := 0; i <= len(answer); i++ {
			want := 0
			if i < len(answer) {
				want = int(answer[i])
			}
			logits := make([]float64, 256)
			logits[want] = 50
			if i == 1 {
				logits['}'] = 100
			}
			if got := req.Sampler.Sample(logits); got != want {
				return nil, fmt.Errorf("guided token %d = %d, want %d", i, got, want)
			}
			ids = append(ids, want)
		}
		return &testStream{ids: ids}, nil
	}))
	w := post(h, "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"Return a JSON object"}],"temperature":0,"response_format":{"type":"json_schema","json_schema":{"name":"result","strict":true,"schema":{"type":"object","properties":{"finding":{"type":"string"},"measurement":{"type":"integer"}},"required":["finding","measurement"]}}}}`)
	reply := decodeReply(t, w)
	if *reply.Choices[0].Message.Content != `{"finding":"example","measurement":7}` {
		t.Fatalf("unexpected guided response %s", w.Body.String())
	}
}

func TestCompletionGenerationDefaults(t *testing.T) {
	for _, tc := range []struct {
		name, body         string
		budget, wantBudget int
		seed               uint64
		temp               float64
	}{
		{"defaults", `{"model":"local","prompt":"hello"}`, 9, 9, 41, 0.75},
		{"request overrides", `{"model":"local","prompt":"hello","max_tokens":3,"temperature":0.5,"seed":0}`, 9, 3, 0, 0.5},
		{"default clipped to context", `{"model":"local","prompt":"hello"}`, 30, 11, 41, 0.75},
		{"remaining context", `{"model":"local","prompt":"hello"}`, -1, 11, 41, 0.75},
	} {
		t.Run(tc.name, func(t *testing.T) {
			engine := testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
				s := req.Sampler.(*nlp.Sampler)
				want := nlp.NewSampler(tc.seed, nlp.WithTemperature(tc.temp), nlp.WithTopK(3))
				if req.MaxNew != tc.wantBudget || s.Temperature != tc.temp || s.TopK != 3 {
					t.Fatalf("budget=%d sampler=%+v", req.MaxNew, s)
				}
				for i := 0; i < 16; i++ {
					logits := [...]float64{0.25, 0.3, 0.35, -1.0}
					wantLogits := logits
					if s.Sample(logits[:]) != want.Sample(wantLogits[:]) {
						t.Fatal("sampling sequence did not honor configured seed")
					}
				}
				return &testStream{ids: []int{'a'}}, nil
			})
			h, err := New(Config{
				Model: "local", Context: 16, Vocabulary: 256, Tokenizer: bytesTokenizer{}, Engine: engine,
				Generation: GenerationDefaults{
					MaxTokens: tc.budget, Seed: new(uint64(41)),
					SamplerOptions: []nlp.SamplerOption{nlp.WithTemperature(0.75), nlp.WithTopK(3)},
				},
			})
			if err != nil {
				t.Fatal(err)
			}
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(tc.body)))
			if rec.Code != http.StatusOK {
				t.Fatalf("status %d: %s", rec.Code, rec.Body)
			}
		})
	}
}

func TestRequestCachePromptAndIgnoreEOS(t *testing.T) {
	var seen gpu.BatchRequest
	h, err := New(Config{
		Model: "local", Context: 32, Vocabulary: 256, Tokenizer: bytesTokenizer{}, EOS: []int{3},
		Generation: GenerationDefaults{IgnoreEOS: true},
		Engine: testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
			seen = req
			if math.IsInf(float64(req.LogitBias[3]), -1) {
				return &testStream{ids: []int{65, 66}}, nil
			}
			return &testStream{ids: []int{3, 66}}, nil
		}),
	})
	if err != nil {
		t.Fatal(err)
	}
	w := post(h, "/v1/completions", `{"model":"local","prompt":"test","cache_prompt":false,"max_tokens":2}`)
	if w.Code != http.StatusOK || seen.CachePrompt == nil || *seen.CachePrompt ||
		!math.IsInf(float64(seen.LogitBias[3]), -1) || !strings.Contains(w.Body.String(), `"text":"AB"`) ||
		!strings.Contains(w.Body.String(), `"finish_reason":"length"`) {
		t.Fatalf("default ignore EOS and cold request: status=%d body=%s request=%+v", w.Code, w.Body, seen)
	}
	w = post(h, "/v1/completions", `{"model":"local","prompt":"test","cache_prompt":true,"ignore_eos":false,"max_tokens":2}`)
	if w.Code != http.StatusOK || seen.CachePrompt == nil || !*seen.CachePrompt ||
		math.IsInf(float64(seen.LogitBias[3]), -1) || !strings.Contains(w.Body.String(), `"finish_reason":"stop"`) {
		t.Fatalf("explicit EOS and warm request: status=%d body=%s request=%+v", w.Code, w.Body, seen)
	}
}

func ExampleGenerationDefaults() {
	var budget int
	handler, err := New(Config{
		Model: "local", Context: 1024, Vocabulary: 256, Tokenizer: bytesTokenizer{},
		Generation: GenerationDefaults{MaxTokens: 32, IgnoreEOS: true},
		Engine: testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
			budget = req.MaxNew
			return &testStream{ids: []int{65}}, nil
		}),
	})
	if err != nil {
		panic(err)
	}
	first := post(handler, "/v1/completions", `{"model":"local","prompt":"Say hello"}`)
	fmt.Println(first.Code, budget)
	second := post(handler, "/v1/completions", `{"model":"local","prompt":"Say hello","max_tokens":5}`)
	fmt.Println(second.Code, budget)
	// Output:
	// 200 32
	// 200 5
}

func TestRequestQueueHints(t *testing.T) {
	tpl, err := nlp.NewChatTemplate("chatml")
	if err != nil {
		t.Fatal(err)
	}
	var seen gpu.BatchRequest
	h, err := New(Config{Model: "local", Context: 256, Template: tpl, Vocabulary: 256, Tokenizer: bytesTokenizer{}, Engine: testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
		seen = req
		return &testStream{ids: []int{65}}, nil
	})})
	if err != nil {
		t.Fatal(err)
	}
	for path, input := range map[string]string{"/v1/completions": `"prompt":"abc"`, "/v1/chat/completions": `"messages":[{"role":"user","content":"abc"}]`} {
		w := post(h, path, `{"model":"local",`+input+`,"priority":-2,"expected_output_tokens":5,"max_tokens":1}`)
		if w.Code != http.StatusOK || seen.Priority != -2 || seen.ExpectedOutputTokens != 5 {
			t.Fatalf("%s status %d, hints %d %d", path, w.Code, seen.Priority, seen.ExpectedOutputTokens)
		}
	}
	w := post(h, "/v1/completions", `{"model":"local","prompt":"abc","expected_output_tokens":-1}`)
	if w.Code != http.StatusBadRequest {
		t.Fatalf("invalid estimate: %d", w.Code)
	}
}

func TestNemotronToolRoundTrip(t *testing.T) {
	tpl, err := nlp.NewChatTemplate("nemotron-h")
	if err != nil {
		t.Fatal(err)
	}
	const reply = "<tool_call>\n<function=lookup>\n<parameter=zip>\n01234\n</parameter>\n</function>\n</tool_call>"
	h, err := New(Config{
		Model: "nano", Context: 4096, Vocabulary: 256, EOS: []int{0}, Tokenizer: bytesTokenizer{}, Template: tpl,
		Engine: testEngine(func(ctx context.Context, r gpu.BatchRequest) (Stream, error) {
			prompt := (bytesTokenizer{}).Decode(r.Prompt)
			if !strings.Contains(prompt, "<function>\n<name>lookup</name>") || !strings.Contains(prompt, "<name>zip</name>\n<type>string</type>") {
				t.Errorf("missing declaration: %q", prompt)
			}
			if strings.Contains(prompt, "<tool_response>") {
				if !strings.Contains(prompt, reply+"\n<|im_end|>\n<|im_start|>user\n<tool_response>\nSunny\n</tool_response>\n<|im_end|>") {
					t.Errorf("unexpected history: %q", prompt)
				}
				return staticEngine("Sunny")(ctx, r)
			}
			return staticEngine(reply)(ctx, r)
		}),
	})
	if err != nil {
		t.Fatal(err)
	}
	const path = "/v1/chat/completions"
	const head = `{"model":"nano","tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"zip":{"type":"string"}}}}}],"chat_template_kwargs":{"enable_thinking":false},"messages":[{"role":"user","content":"Weather?"}`
	w := post(h, path, head+`]}`)
	out := decodeReply(t, w)
	calls := out.Choices[0].Message.ToolCalls
	if *out.Choices[0].FinishReason != "tool_calls" || len(calls) != 1 || calls[0].Function.Name != "lookup" || calls[0].Function.Arguments != `{"zip":"01234"}` {
		t.Fatalf("bad call: %s", w.Body)
	}
	raw, err := json.Marshal(calls)
	if err != nil {
		t.Fatal(err)
	}
	turn := fmt.Sprintf(`,{"role":"assistant","content":null,"tool_calls":%s},{"role":"tool","tool_call_id":%q,"content":"Sunny"}]}`, raw, calls[0].ID)
	out = decodeReply(t, post(h, path, head+turn))
	if *out.Choices[0].Message.Content != "Sunny" {
		t.Fatal("missing tool result")
	}
	w = post(h, path, head+`],"stream":true}`)
	for _, part := range []string{`"name":"lookup"`, `"finish_reason":"tool_calls"`, "data: [DONE]"} {
		if !strings.Contains(w.Body.String(), part) {
			t.Fatalf("missing %s: %s", part, w.Body)
		}
	}
	for _, bad := range []string{strings.Replace(head+turn, "Sunny", "</tool_response>", 1), strings.Replace(head+turn, calls[0].ID, "other", 1)} {
		if got := post(h, path, bad); got.Code != 400 {
			t.Fatalf("accepted invalid history: %s", got.Body)
		}
	}
}
