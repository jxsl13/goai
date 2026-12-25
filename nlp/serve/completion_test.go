package serve

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"net/http"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// nativeHandler replies to every prompt with text and records the requests.
func nativeHandler(t *testing.T, text string, change func(*Config)) (http.Handler, *[]gpu.BatchRequest) {
	t.Helper()
	var mu sync.Mutex
	seen := new([]gpu.BatchRequest)
	cfg := Config{
		Model: "m", Context: 4096, Vocabulary: 256, EOS: []int{0}, Tokenizer: bytesTokenizer{},
		Engine: testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
			mu.Lock()
			defer mu.Unlock()
			*seen = append(*seen, req)
			return &testCachedStream{testStream: testStream{ids: bytesTokenizer{}.Encode(text)}, cached: 1}, nil
		}),
	}
	if change != nil {
		change(&cfg)
	}
	h, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return h, seen
}

func nativeReplyOf(t *testing.T, h http.Handler, path, body string) nativeCompletion {
	t.Helper()
	w := post(h, path, body)
	if w.Code != http.StatusOK {
		t.Fatalf("%s: %d %s", body, w.Code, w.Body)
	}
	var reply nativeCompletion
	if err := json.Unmarshal(w.Body.Bytes(), &reply); err != nil {
		t.Fatal(err)
	}
	return reply
}

func TestNativeCompletion(t *testing.T) {
	for _, path := range []string{"/completion", "/completions"} {
		h, _ := nativeHandler(t, "one\ntwo\x00", nil)
		got := nativeReplyOf(t, h, path, `{"prompt":"hello","n_predict":20,"return_tokens":true,"id_slot":0,"n_cache_reuse":0}`)
		if got.Timings.CacheN != 1 || got.Timings.PromptN != 4 || got.Timings.PredictedN != 8 {
			t.Errorf("timings %+v", got.Timings)
		}
		got.Timings = nativeTimings{}
		want := nativeCompletion{
			Content: "one\ntwo", Tokens: cat("one\ntwo", 0), Stop: true, Model: "m", Predicted: 8, Evaluated: 5,
			Prompt: "hello", HasNewLine: true, StopType: "eos", Cached: 12,
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("%s:\n%+v\nwant\n%+v", path, got, want)
		}
	}
}

func TestNativeCompletionStops(t *testing.T) {
	long := `"stop":["","1","2","3","4","5","wo"]`
	for _, c := range []struct {
		text, fields  string
		content, kind string
		word          string
		predicted     int
	}{
		{"one\ntwo", `"n_predict":3`, "one", "limit", "", 3},
		{"one\ntwo", `"n_predict":0`, "o", "limit", "", 1},
		{"one\ntwo", `"n_predict":-1`, "one\ntwo", "eos", "", 7},
		{"one\ntwo", long, "one\nt", "word", "wo", 7},
		// The first line may have any indentation, the others need two.
		{"a\n  b\n\t\tc\n d", `"n_indent":2`, "a\n  b\n\t\tc\n ", "limit", "", 12},
		{"a\n\n  b", `"n_indent":2`, "a\n", "limit", "", 3},
		{"a\n\n b", `"n_indent":0`, "a\n\n b", "eos", "", 5},
		{"a\n b", `"n_indent":2,"stop":["bc"]`, "a\n ", "limit", "", 4},
		{"a\nbb", `"n_indent":2,"stop":["b!"]`, "a\n", "limit", "", 4}, // "b" is held back
	} {
		h, _ := nativeHandler(t, c.text, nil)
		got := nativeReplyOf(t, h, "/completion", `{"prompt":"p",`+c.fields+`}`)
		if got.Content != c.content || got.StopType != c.kind || got.StoppingWord != c.word || got.Predicted != c.predicted {
			t.Errorf("%q %s: %q %s %q after %d tokens, want %q %s %q after %d", c.text, c.fields,
				got.Content, got.StopType, got.StoppingWord, got.Predicted, c.content, c.kind, c.word, c.predicted)
		}
		if got.Tokens == nil || len(got.Tokens) != 0 {
			t.Errorf("tokens %v without return_tokens, want an empty list", got.Tokens)
		}
	}
}

func TestNativeCompletionTimeLimit(t *testing.T) {
	trace := replyTrace{limit: time.Second}
	start := time.Now()
	for _, c := range []struct {
		after time.Duration
		text  string
		end   bool
	}{{0, "a", false}, {time.Second, "b\n", false}, {2 * time.Second, "c", false}, {2 * time.Second, "d\ne", true}} {
		trace.token(1, start.Add(c.after))
		if got, end := trace.text(c.text); got != c.text || end != c.end {
			t.Errorf("%q after %v: %q, end %v", c.text, c.after, got, end)
		}
	}
}

// slowStream takes a while for each token.
type slowStream struct{ testStream }

func (s *slowStream) Next(ctx context.Context) (int, error) {
	time.Sleep(5 * time.Millisecond)
	return s.testStream.Next(ctx)
}

// The time limit keeps text that waited for a possible stop string.
func TestNativeCompletionTimeLimitKeepsText(t *testing.T) {
	h, _ := nativeHandler(t, "", func(c *Config) {
		c.Engine = testEngine(func(context.Context, gpu.BatchRequest) (Stream, error) {
			return &slowStream{testStream{ids: cat("a\nbcd")}}, nil
		})
	})
	got := nativeReplyOf(t, h, "/completion", `{"prompt":"p","t_max_predict_ms":1,"stop":["\n!","b!"]}`)
	if got.Content != "a\nb" || got.StopType != "limit" || got.Predicted != 3 {
		t.Errorf("%q %s after %d tokens", got.Content, got.StopType, got.Predicted)
	}
}

func TestNativeCompletionTruncated(t *testing.T) {
	small := func(c *Config) { c.Context = 8; c.Generation.MaxTokens = -1 }
	h, seen := nativeHandler(t, "abcdefgh", small)
	got := nativeReplyOf(t, h, "/completion", `{"prompt":"hello","n_predict":100}`)
	if !got.Truncated || got.StopType != "limit" || got.Content != "abc" || (*seen)[0].MaxNew != 3 {
		t.Errorf("reply %+v with MaxNew %d", got, (*seen)[0].MaxNew)
	}
	if got := nativeReplyOf(t, h, "/completion", `{"prompt":"hello","n_predict":2}`); got.Truncated {
		t.Error("a reply that reached n_predict is not truncated")
	}
}

func TestNativeCompletionPrompts(t *testing.T) {
	bos := func(c *Config) { c.BOS = new(1) }
	for _, c := range []struct {
		prompt string
		want   [][]int
	}{
		{`"ab"`, [][]int{cat(1, "ab")}},
		{`[7,8]`, [][]int{{7, 8}}},
		{`[7,"ab",8]`, [][]int{cat(7, "ab", 8)}},
		{`["ab",7]`, [][]int{cat(1, "ab", 7)}},
		{`{"prompt_string":"ab"}`, [][]int{cat(1, "ab")}},
		{`["\u0001ab"]`, [][]int{cat(1, "ab")}},
		{`["a",[7,8],{"prompt_string":["b",9]},["c"]]`, [][]int{cat(1, "a"), {7, 8}, cat(1, "b", 9), cat(1, "c")}},
	} {
		h, seen := nativeHandler(t, "x", bos)
		w := post(h, "/completion", `{"prompt":`+c.prompt+`}`)
		if w.Code != http.StatusOK {
			t.Errorf("%s: %d %s", c.prompt, w.Code, w.Body)
			continue
		}
		// The replies keep the order of the prompts, the engine may not.
		var replies []nativeCompletion
		if len(c.want) == 1 {
			replies = make([]nativeCompletion, 1)
			_ = json.Unmarshal(w.Body.Bytes(), &replies[0])
		} else if err := json.Unmarshal(w.Body.Bytes(), &replies); err != nil {
			t.Fatal(err)
		}
		for i, want := range c.want {
			if len(replies) != len(c.want) || replies[i].Index != i || replies[i].Prompt != (bytesTokenizer{}).Decode(want) {
				t.Errorf("%s: reply %d of %d: %+v", c.prompt, i, len(replies), replies[i])
			}
			if !slices.ContainsFunc(*seen, func(r gpu.BatchRequest) bool { return slices.Equal(r.Prompt, want) }) {
				t.Errorf("%s: no prompt %v", c.prompt, want)
			}
		}
	}
}

func TestNativeCompletionCopies(t *testing.T) {
	h, seen := nativeHandler(t, "x", nil)
	w := post(h, "/completion", `{"prompt":["a","b"],"n_cmpl":3,"seed":5,"temperature":1}`)
	var replies []nativeCompletion
	if err := json.Unmarshal(w.Body.Bytes(), &replies); err != nil {
		t.Fatal(err, w.Body)
	}
	var order string
	for _, r := range replies {
		order += r.Prompt
	}
	if order != "aaabbb" || len(*seen) != 6 {
		t.Fatalf("replies to %q from %d requests", order, len(*seen))
	}
	// Each copy samples with its own seed.
	flat := make([]float64, 256)
	draws := map[string]int{}
	for _, r := range *seen {
		var ids []int
		for range 8 {
			ids = append(ids, r.Sampler.Sample(slices.Clone(flat)))
		}
		draws[fmt.Sprint(ids)]++
	}
	if len(draws) != 3 {
		t.Errorf("%d different draws from 3 seeds", len(draws))
	}
}

func TestNativeCompletionStream(t *testing.T) {
	h, _ := nativeHandler(t, "ab", nil)
	w := post(h, "/completion", `{"prompt":["p","q"],"stream":true,"timings_per_token":true,"response_fields":["index","stop","timings/predicted_n"]}`)
	if strings.Contains(w.Body.String(), "[DONE]") {
		t.Error("native streams end without [DONE], like llama-server")
	}
	text, tokens, final := map[int]string{}, map[int][]int{}, map[int]string{}
	for line := range strings.SplitSeq(w.Body.String(), "\n") {
		data, ok := strings.CutPrefix(line, "data: ")
		if !ok {
			continue
		}
		var chunk nativeChunk
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			t.Fatal(err)
		}
		if chunk.Stop {
			final[chunk.Index] = data
			continue
		}
		text[chunk.Index] += chunk.Content
		tokens[chunk.Index] = append(tokens[chunk.Index], chunk.Tokens...)
		if chunk.Predicted != len(tokens[chunk.Index]) || chunk.Evaluated != 1 || chunk.Timings == nil || chunk.Timings.PredictedN != chunk.Predicted {
			t.Errorf("chunk %s", data)
		}
	}
	for i := range 2 {
		want := fmt.Sprintf(`{"index":%d,"stop":true,"timings/predicted_n":2}`, i)
		if text[i] != "ab" || !slices.Equal(tokens[i], cat("ab")) || final[i] != want {
			t.Errorf("reply %d: %q %v, last event %s", i, text[i], tokens[i], final[i])
		}
	}
}

func TestNativeCompletionFields(t *testing.T) {
	h, _ := nativeHandler(t, "ab", nil)
	for _, c := range []struct{ fields, want string }{
		{`["content","timings/prompt_n","nope","timings/nope","content/x"]`, `{"content":"ab","timings/prompt_n":0}`},
		{`[""]`, `{}`},
	} {
		w := post(h, "/completion", `{"prompt":"p","response_fields":`+c.fields+`}`)
		if got := strings.TrimSpace(w.Body.String()); got != c.want {
			t.Errorf("%s: %s, want %s", c.fields, got, c.want)
		}
	}
}

func TestNativeCompletionProbabilities(t *testing.T) {
	var requested int
	scored := func(c *Config) { c.Engine = scoredEngine("abSTOP", &requested) }
	h, _ := nativeHandler(t, "", scored)
	got := nativeReplyOf(t, h, "/completion", `{"prompt":"p","n_probs":1,"stop":["STOP"]}`).Probabilities
	if requested != 1 {
		t.Errorf("asked the engine for %d candidates", requested)
	}
	checkScores(t, got, "ab", 1) // without those of the stop string
	w := post(h, "/completion", `{"prompt":"p","n_probs":1,"stream":true}`)
	if n := strings.Count(w.Body.String(), `"completion_probabilities":[{`); n != 6 {
		t.Errorf("%d of 6 events have probabilities: %s", n, w.Body)
	}
	plain, seen := nativeHandler(t, "x", nil)
	if nativeReplyOf(t, plain, "/completion", `{"prompt":"p","n_probs":0}`); (*seen)[0].Logprobs != nil {
		t.Error("n_probs 0 asked for log probabilities")
	}
}

func TestNativeCompletionConstraints(t *testing.T) {
	banned := float32(math.Inf(-1))
	h, seen := nativeHandler(t, "x", nil)
	for _, c := range []struct {
		fields string
		want   map[int]float32
	}{
		{`"logit_bias":[[7,1.5],["ab",-2],["c",false]]`, map[int]float32{7: 1.5, 'a': -2, 'b': -2, 'c': banned}},
		{`"logit_bias":{"7":1.5,"c":false}`, map[int]float32{7: 1.5, 'c': banned}},
		{`"logit_bias":[]`, map[int]float32{}},
	} {
		*seen = nil
		nativeReplyOf(t, h, "/completion", `{"prompt":"p",`+c.fields+`}`)
		if got := (*seen)[0].LogitBias; !maps.Equal(got, c.want) {
			t.Errorf("%s: %v", c.fields, got)
		}
	}
	// The sampler prefers "z", which neither constraint allows.
	logits := make([]float64, 256)
	logits['z'], logits['{'], logits['r'] = 9, 1, 1
	for _, c := range []struct {
		fields string
		want   int
	}{
		{`"grammar":"root ::= \"red\""`, 'r'},
		{`"grammar":"root ::= \"{\""`, '{'},
		{`"json_schema":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false}`, '{'},
	} {
		*seen = nil
		nativeReplyOf(t, h, "/completion", `{"prompt":"p","temperature":0,`+c.fields+`}`)
		if got := (*seen)[0].Sampler.Sample(slices.Clone(logits)); got != c.want {
			t.Errorf("%s: sampled %q, want %q", c.fields, rune(got), rune(c.want))
		}
	}
}

// Requests as the llama.vim and llama.vscode editor plugins send them.
func TestInfillEditorPlugins(t *testing.T) {
	var seen gpu.BatchRequest
	h := infillHandler(t, &FIMTokens{300, 301, 302, -1, -1}, false, &seen)
	for _, c := range []struct{ name, body, want string }{
		{"vim warm-up", `{"id_slot":0,"input_prefix":"","input_suffix":"","input_extra":[{"text":"x","time":[1,2],"filename":"f"}],"prompt":"","n_predict":0,"temperature":0.0,
			"samplers":[],"stream":false,"cache_prompt":true,"t_max_prompt_ms":1,"t_max_predict_ms":1,"response_fields":[""]}`, `{}`},
		{"vim", `{"id_slot":0,"input_prefix":"a\n","input_suffix":"\nb\n","input_extra":[],"prompt":"  ","n_predict":128,"stop":[],"n_cmpl":1,"n_indent":2,
			"top_k":40,"top_p":0.90,"samplers":["top_k","top_p","infill"],"stream":false,"cache_prompt":true,"t_max_prompt_ms":500,"t_max_predict_ms":1000,
			"response_fields":["content","timings/predicted_n","truncated","tokens_cached"]}`, `{"content":"mid","timings/predicted_n":3,"tokens_cached":10,"truncated":false}`},
		{"vscode", `{"id_slot":0,"input_prefix":"a","input_suffix":"b","input_extra":[],"prompt":"","n_predict":128,"n_cmpl":2,"top_k":40,"top_p":0.99,
			"stream":false,"samplers":["top_k","top_p","infill"],"cache_prompt":true,"n_indent":4,"t_max_prompt_ms":500,"t_max_predict_ms":2500}`, `"index":1,"content":"mid"`},
	} {
		w := post(h, "/infill", c.body)
		if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), c.want) {
			t.Errorf("%s: %d %s, want %s", c.name, w.Code, w.Body, c.want)
		}
	}
}

func TestNativeCompletionErrors(t *testing.T) {
	h, _ := nativeHandler(t, "x", nil)
	for _, c := range []struct{ body, want string }{
		{`{}`, `"prompt" is required`},
		{`{"prompt":[]}`, "must not be empty"},
		{`{"prompt":""}`, "at least one token"},
		{`{"prompt":[1,300]}`, "outside the vocabulary"},
		{`{"prompt":[1,-2]}`, "must be a string or an array"},
		{`{"prompt":{}}`, `needs a "prompt_string"`},
		{`{"prompt":{"prompt_string":"a","multimodal_data":["eA=="]}}`, "multimodal_data is not supported"},
		{`{"prompt":"a","min_keep":1}`, "min_keep"},
		{`{"prompt":"a","post_sampling_probs":true}`, "post_sampling_probs"},
		{`{"prompt":"a","return_progress":true}`, "return_progress"},
		{`{"prompt":"a","n_cmpl":0}`, "n_cmpl must be between"},
		{`{"prompt":"a","n":2000}`, "n_cmpl must be between"},
		{`{"prompt":["a","b"],"n_cmpl":1000}`, "at most 1024 completions"},
		{`{"prompt":"a","n_probs":-1}`, "n_probs must be nonnegative"},
		{`{"prompt":"a","n_probs":1}`, "n_probs is not supported by this engine"},
		{`{"prompt":"a","n_indent":-1}`, "n_indent"},
		{`{"prompt":"a","t_max_predict_ms":-2}`, "t_max_predict_ms"},
		{`{"prompt":"a","sse_ping_interval":-2}`, "sse_ping_interval"},
		{`{"prompt":"a","n_predict":1,"max_tokens":1}`, "only one of n_predict and max_tokens"},
		{`{"prompt":"a","grammar":"root ::= \"a\"","json_schema":{"type":"object"}}`, "only one of grammar and json_schema"},
		{`{"prompt":"a","grammar":"root ::= nope"}`, "grammar: "},
		{`{"prompt":"a","grammar":"root ::= \"a\"","ignore_eos":true}`, "requires end-of-generation tokens"},
		{`{"prompt":"a","json_schema":{"type":"string"}}`, "root must have type object"},
		{`{"prompt":"a","json_schema":[]}`, "json_schema must be an object"},
		{`{"prompt":"a","logit_bias":[[1]]}`, "logit_bias must be a list"},
		{`{"prompt":"a","logit_bias":[[1,true]]}`, "from -100 to 100"},
		{`{"prompt":"a","logit_bias":[[300,1]]}`, "invalid logit_bias"},
		{`{"prompt":"a","messages":[{"role":"user","content":"x"}]}`, "chat parameters"},
		{`{"prompt":"a","unknown":1}`, "unknown field"},
	} {
		w := post(h, "/completion", c.body)
		var reply errorResponse
		_ = json.Unmarshal(w.Body.Bytes(), &reply)
		if w.Code != http.StatusBadRequest || !strings.Contains(reply.Error.Message, c.want) {
			t.Errorf("%s: %d %s, want %q", c.body, w.Code, w.Body, c.want)
		}
	}
}

// An error before the first event keeps its HTTP status, a later one becomes
// an event, and either ends the other replies.
func TestNativeCompletionEngineErrors(t *testing.T) {
	full := func(c *Config) {
		c.Engine = testEngine(func(context.Context, gpu.BatchRequest) (Stream, error) { return nil, gpu.ErrBatchQueueFull })
	}
	for _, body := range []string{`{"prompt":"a"}`, `{"prompt":["a","b"],"stream":true}`} {
		h, _ := nativeHandler(t, "", full)
		if w := post(h, "/completion", body); w.Code != http.StatusTooManyRequests || w.Header().Get("Content-Type") != "application/json" {
			t.Errorf("%s: %d %s", body, w.Code, w.Body)
		}
	}
	late := func(c *Config) {
		c.Engine = testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
			if req.Prompt[0] == 'a' {
				return &failingStream{ids: cat("x")}, nil
			}
			return blockedStream{}, nil
		})
	}
	h, _ := nativeHandler(t, "", late)
	w := post(h, "/completion", `{"prompt":["a","b"],"stream":true}`)
	if body := w.Body.String(); w.Code != http.StatusOK || !strings.Contains(body, `"content":"x"`) || !strings.Contains(body, `"message":"broken"`) {
		t.Errorf("%d %s", w.Code, body)
	}
}

type failingStream struct{ ids []int }

func (s *failingStream) Next(context.Context) (int, error) {
	if len(s.ids) == 0 {
		return 0, errors.New("broken")
	}
	id := s.ids[0]
	s.ids = s.ids[1:]
	return id, nil
}

type blockedStream struct{}

func (blockedStream) Next(ctx context.Context) (int, error) {
	<-ctx.Done()
	return 0, ctx.Err()
}

// A seed of -1 is random, as in llama-server.
func TestRandomSeed(t *testing.T) {
	draw := func(seed int64) string {
		sampler, err := makeSampler(completionRequest{Seed: &seed}, GenerationDefaults{SamplerOptions: []nlp.SamplerOption{nlp.WithTemperature(1)}})
		if err != nil {
			t.Fatal(err)
		}
		var ids []int
		for range 16 {
			ids = append(ids, sampler.Sample(make([]float64, 256)))
		}
		return fmt.Sprint(ids)
	}
	if draw(7) != draw(7) || draw(-1) == draw(-1) {
		t.Error("seed 7 must repeat and seed -1 must not")
	}
}
