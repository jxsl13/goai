package serve

import (
	"context"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

func TestSingleModelRequestNames(t *testing.T) {
	for _, strict := range []bool{false, true} {
		h, err := New(Config{
			Model: "qwen", Aliases: []string{"alias"}, AllowAnyModelName: !strict,
			Context: 128, Vocabulary: 256, Tokenizer: bytesTokenizer{}, Engine: staticEngine("reply"),
		})
		if err != nil {
			t.Fatal(err)
		}
		for _, name := range []string{"qwen", "alias", "gpt-4o-mini"} {
			w := post(h, "/v1/completions", fmt.Sprintf(`{"model":%q,"prompt":"hello"}`, name))
			if strict && name == "gpt-4o-mini" {
				if w.Code != 404 || !strings.Contains(w.Body.String(), "model_not_found") {
					t.Fatalf("strict model name returned %d: %s", w.Code, w.Body)
				}
			} else if out := decodeReply(t, w); out.Model != "qwen" {
				t.Fatalf("model %q returned %q", name, out.Model)
			}
		}
	}
}

func TestChatRequestMetadataAndThinking(t *testing.T) {
	const prefix = `{"model":"qwen","messages":[{"role":"user","content":"Hello"}]`
	const off = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
	const on = "<|im_start|>assistant\n<think>\n"
	var baseline string
	for _, tc := range []struct {
		name, fields, suffix string
		penalty              float64
	}{
		{"default", "", off, 0},
		{"metadata", `,"user":"u","store":false,"metadata":{"trace":"test"},"service_tier":"auto","prompt_cache_key":"key","safety_identifier":"sid","cache_prompt":true,"parallel_tool_calls":true,"modalities":["text"]`, off, 0},
		{"kwargs", `,"chat_template_kwargs":{"enable_thinking":true}`, on, 0},
		{"effort", `,"reasoning_effort":"low","repeat_penalty":1.1`, on, 1.1},
		{"effort-none", `,"reasoning_effort":"minimal"`, off, 0},
		{"explicit-thinking", `,"reasoning_effort":"high","chat_template_kwargs":{"enable_thinking":false}`, off, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := newTestHandler(t, testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
				prompt := (bytesTokenizer{}).Decode(req.Prompt)
				if !strings.HasSuffix(prompt, tc.suffix) {
					t.Fatalf("prompt = %q, want suffix %q", prompt, tc.suffix)
				}
				if tc.name == "default" {
					baseline = prompt
				}
				if tc.name == "metadata" && prompt != baseline {
					t.Fatalf("metadata changed the prompt: %q, baseline %q", prompt, baseline)
				}
				if sampler := req.Sampler.(*nlp.Sampler); sampler.RepeatPenalty != tc.penalty {
					t.Fatalf("repetition penalty = %g, want %g", sampler.RepeatPenalty, tc.penalty)
				}
				output := "reply"
				if tc.suffix == on {
					output = "Greet.\n</think>\n\nreply"
				}
				return &testStream{ids: (bytesTokenizer{}).Encode(output)}, nil
			}))
			w := post(h, "/v1/chat/completions", prefix+tc.fields+"}")
			out := decodeReply(t, w)
			msg := out.Choices[0].Message
			wantThought := tc.suffix == on
			if *msg.Content != "reply" || (msg.ReasoningContent != nil) != wantThought ||
				(wantThought && *msg.ReasoningContent != "Greet.\n") {
				t.Fatalf("unexpected reply: %s", w.Body)
			}
		})
	}
}

func TestChatRequestUnsupportedControls(t *testing.T) {
	h := newTestHandler(t, staticEngine("unused"))
	const prefix = `{"model":"qwen","messages":[{"role":"user","content":"Hello"}],`
	for fields, want := range map[string]string{
		`"usr":"typo"`:             `unknown field \"usr\"`,
		`"tool_choice":"required"`: "tool_choice required is unsupported",
		`"tool_choice":{"type":"function","function":{"name":"f"}}`: "named function tool_choice is unsupported",
		`"logprobs":true`:                          "logprobs are not supported by this engine",
		`"chat_template_kwargs":{"thinking":true}`: `unknown field \"thinking\"`,
		`"modalities":["audio"]`:                   "modalities only supports",
	} {
		w := post(h, "/v1/chat/completions", prefix+fields+"}")
		if w.Code != 400 || !strings.Contains(w.Body.String(), want) {
			t.Fatalf("field %s returned %d: %s", fields, w.Code, w.Body)
		}
	}
}

func TestParallelToolCallsLimit(t *testing.T) {
	tools := `"tools":[{"type":"function","function":{"name":"first"}},{"type":"function","function":{"name":"second"}}]`
	answer := "<tool_call>\n<function=first>\n</function>\n</tool_call>\n<tool_call>\n<function=second>\n</function>\n</tool_call>"
	h := newTestHandler(t, staticEngine(answer))
	for _, parallel := range []bool{true, false} {
		for _, stream := range []bool{true, false} {
			body := fmt.Sprintf(`{"model":"qwen","messages":[{"role":"user","content":"Use tools"}],"parallel_tool_calls":%t,"stream":%t,%s}`, parallel, stream, tools)
			w := post(h, "/v1/chat/completions", body)
			for name, want := range map[string]bool{"first": true, "second": parallel} {
				if w.Code != 200 || strings.Contains(w.Body.String(), `"name":"`+name+`"`) != want {
					t.Fatalf("parallel=%t stream=%t returned %d: %s", parallel, stream, w.Code, w.Body)
				}
			}
		}
	}
}

func TestChatThinkingDefaultAndRequestOverrides(t *testing.T) {
	template, err := nlp.NewChatTemplate("qwen35")
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name, fields string
		configured   bool
		wantThinking bool
	}{
		{"on", "", true, true},
		{"off", "", false, false},
		{"explicit effort wins", `,"reasoning_effort":"none"`, true, false},
		{"template kwargs win", `,"reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":true}`, false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h, err := New(Config{
				Model: "qwen", Context: 2048, Vocabulary: 256,
				Template: template, Tokenizer: bytesTokenizer{},
				Generation: GenerationDefaults{EnableThinking: &tc.configured},
				Engine: testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
					prompt := (bytesTokenizer{}).Decode(req.Prompt)
					thinking := strings.HasSuffix(prompt, "<|im_start|>assistant\n<think>\n")
					if thinking != tc.wantThinking {
						t.Fatalf("prompt = %q, want thinking %t", prompt, tc.wantThinking)
					}
					return &testStream{ids: (bytesTokenizer{}).Encode("reply")}, nil
				}),
			})
			if err != nil {
				t.Fatal(err)
			}
			body := `{"model":"qwen","messages":[{"role":"user","content":"Hello"}]` + tc.fields + "}"
			decodeReply(t, post(h, "/v1/chat/completions", body))
		})
	}
}

func TestAdaptivePRequestFieldsAccepted(t *testing.T) {
	h := newTestHandler(t, staticEngine("reply"))
	w := post(h, "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"Hi"}],"adaptive_target":0.3,"adaptive_decay":0.9}`)
	if out := decodeReply(t, w); *out.Choices[0].Message.Content != "reply" {
		t.Fatalf("unexpected reply: %s", w.Body)
	}
}

// TestSamplersField checks which sampler a request gets for its "samplers",
// adaptive-p and server default settings.
func TestSamplersField(t *testing.T) {
	var got nlp.TokenSampler
	cfg := Config{Model: "qwen", Context: 128, Vocabulary: 256, Tokenizer: bytesTokenizer{}, Generation: GenerationDefaults{
		SamplerOptions: []nlp.SamplerOption{nlp.WithTemperature(0.8), nlp.WithTopK(40), nlp.WithTopP(0.9), nlp.WithTemperatureLast()},
	}}
	cfg.Engine = testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
		got = req.Sampler
		return &testStream{ids: []int{65}}, nil
	})
	chain := func(stages ...nlp.SamplerStage) func(nlp.TokenSampler) bool {
		return func(s nlp.TokenSampler) bool {
			c, ok := s.(*nlp.SamplerChain)
			return ok && slices.Equal(c.Stages, stages)
		}
	}
	plain := func(temperature float64, topK int, topP float64) func(nlp.TokenSampler) bool {
		return func(s nlp.TokenSampler) bool {
			p, ok := s.(*nlp.Sampler)
			return ok && p.Temperature == temperature && p.TopK == topK && p.TopP == topP
		}
	}
	listed := []nlp.SamplerStage{nlp.StageTopP, nlp.StageTopK}
	for _, tc := range []struct {
		fields   string
		defaults []nlp.SamplerStage
		want     func(nlp.TokenSampler) bool // nil: the request is refused
	}{
		{``, nil, plain(0.8, 40, 0.9)},
		{`,"samplers":null`, nil, plain(0.8, 40, 0.9)},
		{`,"samplers":["top_k","temperature"]`, nil, plain(0.8, 40, 0)},
		{`,"samplers":"kt"`, nil, plain(0.8, 40, 0)},
		{`,"samplers":[]`, nil, plain(1, 0, 0)},
		{`,"samplers":["top_p","top_k"]`, nil, chain(listed...)},
		{``, listed, chain(listed...)},
		{`,"samplers":null`, listed, chain(listed...)},
		{`,"samplers":"k"`, listed, plain(1, 40, 0)},
		{`,"adaptive_target":0.3`, nil, plain(0.8, 40, 0.9)},
		{`,"samplers":["top_k","infill"]`, nil, chain(nlp.StageTopK, nlp.StageInfill)},
		{`,"samplers":"ka"`, nil, plain(1, 40, 0)},
		{`,"samplers":"ka","adaptive_target":0.3,"adaptive_decay":0.5`, nil, chain(nlp.StageTopK, nlp.StageAdaptiveP)},
		{`,"samplers":"ka","adaptive_target":1.5`, nil, nil},
		{`,"samplers":"ka","adaptive_target":0.3,"adaptive_decay":1`, nil, nil},
		{`,"samplers":"kz"`, nil, nil},
		{`,"samplers":3`, nil, nil},
	} {
		cfg.Generation.Samplers = tc.defaults
		h, err := New(cfg)
		if err != nil {
			t.Fatal(err)
		}
		got = nil
		w := post(h, "/v1/completions", `{"model":"qwen","prompt":"AB"`+tc.fields+`}`)
		if tc.want == nil {
			if w.Code != http.StatusBadRequest {
				t.Errorf("%s: status %d, want 400", tc.fields, w.Code)
			}
			continue
		}
		if w.Code != http.StatusOK || !tc.want(got) {
			t.Errorf("%s with default %v: status %d, sampler %+v", tc.fields, tc.defaults, w.Code, got)
		}
	}
}

// TestSamplingRequestFields checks that llama-server's sampling fields reach
// the sampler and that the server's defaults stay where a request is silent.
func TestSamplingRequestFields(t *testing.T) {
	var got nlp.Sampler
	last := 64
	cfg := Config{Model: "qwen", Context: 128, Vocabulary: 256, Tokenizer: bytesTokenizer{}, Generation: GenerationDefaults{
		SamplerOptions: []nlp.SamplerOption{nlp.WithTypical(1), nlp.WithTopNSigma(-1), nlp.WithXTCThreshold(0.1), nlp.WithDynamicTemperature(0, 1.5), nlp.WithDRYBase(1.75), nlp.WithDRYAllowedLength(2)},
		DRYLastN:       &last, DRYBreakers: []string{":"},
	}}
	cfg.Engine = testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
		got = *req.Sampler.(*nlp.Sampler)
		return &testStream{ids: []int{65}}, nil
	})
	h, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	last = 1 // The handler owns its copy.
	for _, tc := range []struct {
		fields string
		want   func(nlp.Sampler) bool // nil: the request is refused
	}{
		{``, func(s nlp.Sampler) bool {
			return s.Typical == 1 && s.TopNSigma == -1 && s.XTCProbability == 0 && s.DynaTempRange == 0 && s.DRYMultiplier == 0 && s.DRYBreakers == nil
		}},
		{`,"typical_p":0.5,"top_n_sigma":2`, func(s nlp.Sampler) bool { return s.Typical == 0.5 && s.TopNSigma == 2 }},
		{`,"xtc_probability":0.4`, func(s nlp.Sampler) bool { return s.XTCProbability == 0.4 && s.XTCThreshold == 0.1 }},
		{`,"xtc_probability":0.4,"xtc_threshold":0.2`, func(s nlp.Sampler) bool { return s.XTCThreshold == 0.2 }},
		{`,"dynatemp_range":0.3`, func(s nlp.Sampler) bool { return s.DynaTempRange == 0.3 && s.DynaTempExp == 1.5 }},
		{`,"dynatemp_range":0.3,"dynatemp_exponent":2`, func(s nlp.Sampler) bool { return s.DynaTempExp == 2 }},
		{`,"dry_multiplier":0.8`, func(s nlp.Sampler) bool {
			return s.DRYMultiplier == 0.8 && s.DRYBase == 1.75 && s.DRYAllowedLen == 2 && s.DRYRange == 64 && slices.Equal(s.DRYBreakers, []int{':'})
		}},
		{`,"dry_multiplier":0.8,"dry_base":2,"dry_allowed_length":4,"dry_penalty_last_n":-1,"dry_sequence_breakers":["\n","#"]`, func(s nlp.Sampler) bool {
			return s.DRYBase == 2 && s.DRYAllowedLen == 4 && s.DRYRange == 0 && slices.Equal(s.DRYBreakers, []int{'\n', '#'})
		}},
		{`,"dry_multiplier":0.8,"dry_penalty_last_n":0`, func(s nlp.Sampler) bool { return s.DRYMultiplier == 0 }},
		{`,"backend_sampling":true`, func(nlp.Sampler) bool { return true }},
		{`,"typical_p":1.5`, nil},
		{`,"xtc_probability":-1`, nil},
		{`,"dynatemp_range":-1`, nil},
		{`,"dynatemp_exponent":0`, nil},
		{`,"dry_multiplier":-1`, nil},
		{`,"dry_base":0.5`, nil},
		{`,"dry_allowed_length":0`, nil},
		{`,"dry_penalty_last_n":-2`, nil},
		{`,"dry_sequence_breakers":[]`, nil},
		{`,"dry_sequence_breakers":[""]`, nil},
	} {
		got = nlp.Sampler{}
		w := post(h, "/v1/completions", `{"model":"qwen","prompt":"AB"`+tc.fields+`}`)
		if tc.want == nil {
			if w.Code != http.StatusBadRequest {
				t.Errorf("%s: status %d, want 400", tc.fields, w.Code)
			}
		} else if w.Code != http.StatusOK || !tc.want(got) {
			t.Errorf("%s: status %d %s, sampler %+v", tc.fields, w.Code, w.Body, got)
		}
	}
	cfg.Generation.DRYLastN = new(-2)
	if _, err := New(cfg); err == nil {
		t.Error("a DRY range of -2 was accepted")
	}
}

// TestSamplerOrderKeepsDRYBreakers checks that a custom order gets the
// server's DRY sequence breakers, which are set after the sampler is built.
func TestSamplerOrderKeepsDRYBreakers(t *testing.T) {
	var got nlp.TokenSampler
	cfg := Config{Model: "qwen", Context: 128, Vocabulary: 256, Tokenizer: bytesTokenizer{}, Generation: GenerationDefaults{
		SamplerOptions: []nlp.SamplerOption{nlp.WithDRY(1), nlp.WithTopK(4)},
		Samplers:       []nlp.SamplerStage{nlp.StageTopK, nlp.StageDRY},
		DRYBreakers:    []string{"\n"},
	}}
	cfg.Engine = testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
		got = req.Sampler
		return &testStream{ids: []int{65}}, nil
	})
	h, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	post(h, "/v1/completions", `{"model":"qwen","prompt":"AB"}`)
	if c, ok := got.(*nlp.SamplerChain); !ok || !slices.Contains(c.Sampler.DRYBreakers, '\n') {
		t.Errorf("sampler %+v lacks the line break as a breaker", got)
	}
}

func TestRepeatLastN(t *testing.T) {
	window := 0
	cfg := Config{
		Model: "qwen", Context: 128, Vocabulary: 256, Tokenizer: bytesTokenizer{},
		Generation: GenerationDefaults{
			RepeatLastN:    &window,
			SamplerOptions: []nlp.SamplerOption{nlp.WithRepeatPenalty(2), nlp.WithTemperature(0)},
		},
	}
	var got int
	cfg.Engine = testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
		s := req.Sampler.(*nlp.Sampler)
		got = s.SampleWithHistory([]float64{2, 1.5, 0}, []int{0, 2})
		return &testStream{ids: []int{65}}, nil
	})
	h, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	window = 64 // The handler owns its copy.
	for _, tc := range []struct {
		fields string
		want   int
	}{
		{"", 0},
		{`,"repeat_last_n":2`, 1},
		{`,"repeat_last_n":1`, 0},
		{`,"repeat_last_n":0,"repeat_penalty":3`, 0},
		{"", 0},
	} {
		got = -1
		w := post(h, "/v1/completions", `{"model":"qwen","prompt":"AB","frequency_penalty":1,"presence_penalty":1`+tc.fields+"}")
		if w.Code != 200 || got != tc.want {
			t.Errorf("%s: token %d, want %d, response %s", tc.fields, got, tc.want, w.Body)
		}
	}
	for _, n := range []string{"-1", "2147483648"} {
		w := post(h, "/v1/completions", `{"model":"qwen","prompt":"AB","repeat_last_n":`+n+"}")
		if w.Code != 400 || !strings.Contains(w.Body.String(), "repeat_last_n") {
			t.Errorf("window %s: %d %s", n, w.Code, w.Body)
		}
	}
	window = -1
	if _, err := New(cfg); err == nil {
		t.Fatal("accepted negative default window")
	}
}
