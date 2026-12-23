package serve

import (
	"bufio"
	"context"
	"encoding/json"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp/gpu"
)

// scoredTestStream reports token i with log probability -(i+1)/10 and, as
// candidates, the token itself and then 'z', '!', ... up to top entries.
type scoredTestStream struct {
	testStream
	top, step int
}

func (s *scoredTestStream) NextToken(ctx context.Context) (gpu.BatchToken, error) {
	id, err := s.Next(ctx)
	if err != nil {
		return gpu.BatchToken{}, err
	}
	s.step++
	lp := -float32(s.step) / 10
	out := gpu.BatchToken{ID: id, Logprobs: []gpu.TokenLogprob{{ID: id, Logprob: lp}}}
	for i, c := range []int{id, 'z', '!', '?'}[:min(s.top, 4)] {
		out.Logprobs = append(out.Logprobs, gpu.TokenLogprob{ID: c, Logprob: lp - float32(i)})
	}
	return out, nil
}

type logprobsReply struct {
	Choices []struct {
		Logprobs *choiceLogprobs `json:"logprobs"`
	} `json:"choices"`
}

func scoredEngine(text string, requested *int) testEngine {
	return func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
		top := -1
		if req.Logprobs != nil {
			top = *req.Logprobs
		}
		*requested = top
		return &scoredTestStream{testStream: testStream{ids: (bytesTokenizer{}).Encode(text)}, top: max(top, 0)}, nil
	}
}

// checkScores checks the scores scoredTestStream reports for text.
func checkScores(t *testing.T, got []tokenLogprob, text string, top int) {
	t.Helper()
	if len(got) != len(text) {
		t.Fatalf("got %d token scores, want %d: %+v", len(got), len(text), got)
	}
	for i, e := range got {
		piece := text[i : i+1]
		if e.ID != int(text[i]) || e.Token != piece || !slices.Equal(e.Bytes, []int{int(text[i])}) ||
			math.Abs(e.Logprob+float64(i+1)/10) > 1e-6 || len(e.TopLogprobs) != top {
			t.Fatalf("token %d = %+v, want %q at %g with %d candidates", i, e, piece, -float64(i+1)/10, top)
		}
		for j, c := range e.TopLogprobs {
			want := []int{int(text[i]), 'z', '!', '?'}[j]
			if c.ID != want || c.Token != string(rune(want)) || math.Abs(c.Logprob-(e.Logprob-float64(j))) > 1e-6 {
				t.Fatalf("token %d candidate %d = %+v", i, j, c)
			}
		}
	}
}

func TestLogprobs(t *testing.T) {
	var requested int
	h := newTestHandler(t, scoredEngine("reply", &requested))
	for _, tc := range []struct {
		name, path, fields string
		top                int
	}{
		{"chat", "/v1/chat/completions", `"logprobs":true,"top_logprobs":2`, 2},
		{"chat without candidates", "/v1/chat/completions", `"logprobs":true`, 0},
		{"chat clamped", "/v1/chat/completions", `"logprobs":true,"top_logprobs":50`, 20},
		{"text", "/v1/completions", `"logprobs":3`, 3},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := `{"model":"qwen","messages":[{"role":"user","content":"Hi"}],` + tc.fields + `}`
			if tc.path == "/v1/completions" {
				body = `{"model":"qwen","prompt":"Hi",` + tc.fields + `}`
			}
			w := post(h, tc.path, body)
			decodeReply(t, w)
			if requested != tc.top {
				t.Fatalf("engine got %d candidates, want %d", requested, tc.top)
			}
			var out logprobsReply
			if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil || out.Choices[0].Logprobs == nil {
				t.Fatalf("no logprobs in %s (%v)", w.Body, err)
			}
			checkScores(t, out.Choices[0].Logprobs.Content, "reply", min(tc.top, 4))
		})
	}
	w := post(h, "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"Hi"}]}`)
	if requested != -1 || strings.Contains(w.Body.String(), `"content":[`) {
		t.Fatalf("logprobs reported without a request (engine got %d): %s", requested, w.Body)
	}
}

// TestLogprobsStream checks that streamed chunks carry, in order, the scores
// of every generated token, including those the stop filter held back.
func TestLogprobsStream(t *testing.T) {
	var requested int
	h := newTestHandler(t, scoredEngine("reply", &requested))
	for _, tc := range []struct{ path, body, text string }{
		{"/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"Hi"}],"stream":true,"logprobs":true,"top_logprobs":1}`, "reply"},
		{"/v1/completions", `{"model":"qwen","prompt":"Hi","stream":true,"logprobs":1}`, "reply"},
		{"/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"Hi"}],"stream":true,"logprobs":true,"top_logprobs":1,"stop":["ly"]}`, "reply"},
		{"/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"Hi"}],"stream":true,"logprobs":true,"top_logprobs":1,"stop":["lyx"]}`, "reply"},
	} {
		w := post(h, tc.path, tc.body)
		var got []tokenLogprob
		scanner := bufio.NewScanner(w.Body)
		for scanner.Scan() {
			line, ok := strings.CutPrefix(scanner.Text(), "data: ")
			if !ok || line == "[DONE]" {
				continue
			}
			var chunk logprobsReply
			if err := json.Unmarshal([]byte(line), &chunk); err != nil {
				t.Fatal(err)
			}
			if len(chunk.Choices) > 0 && chunk.Choices[0].Logprobs != nil {
				got = append(got, chunk.Choices[0].Logprobs.Content...)
			}
		}
		checkScores(t, got, tc.text, 1)
	}
}

func TestLogprobsRequestErrors(t *testing.T) {
	var requested int
	h := newTestHandler(t, scoredEngine("reply", &requested))
	chat := `{"model":"qwen","messages":[{"role":"user","content":"Hi"}],`
	text := `{"model":"qwen","prompt":"Hi",`
	for _, tc := range []struct{ path, body, want string }{
		{"/v1/chat/completions", chat + `"top_logprobs":2}`, "top_logprobs requires logprobs"},
		{"/v1/chat/completions", chat + `"logprobs":false,"top_logprobs":2}`, "top_logprobs requires logprobs"},
		{"/v1/chat/completions", chat + `"logprobs":3}`, "logprobs must be a boolean"},
		{"/v1/chat/completions", chat + `"logprobs":true,"top_logprobs":-1}`, "top_logprobs must be nonnegative"},
		{"/v1/completions", text + `"logprobs":true}`, "logprobs must be a nonnegative integer"},
		{"/v1/completions", text + `"logprobs":-1}`, "logprobs must be a nonnegative integer"},
		{"/v1/completions", text + `"logprobs":1,"top_logprobs":1}`, "top_logprobs applies to chat"},
	} {
		w := post(h, tc.path, tc.body)
		if w.Code != 400 || !strings.Contains(w.Body.String(), tc.want) {
			t.Errorf("%s returned %d: %s", tc.body, w.Code, w.Body)
		}
	}
	unscored := newTestHandler(t, staticEngine("reply"))
	w := post(unscored, "/v1/completions", text+`"logprobs":0}`)
	if w.Code != 400 || !strings.Contains(w.Body.String(), "not supported by this engine") {
		t.Errorf("engine without scores returned %d: %s", w.Code, w.Body)
	}
}
