package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math/bits"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/nlp/serve"
)

type censusGuide interface {
	GuidedMask() []uint32
	TryAcceptGuidedToken(int) bool
}

// The observation pass sees a fresh guide on an identical request. Counting
// masks during inference would defeat gollama's greedy shortlist fast path.
type censusEngine struct {
	inner  serve.Engine
	tokens []int
	prompt []int
	replay bool
	guide  censusGuide
}

func (e *censusEngine) Submit(ctx context.Context, req gpu.BatchRequest) (serve.Stream, error) {
	if e.replay {
		guide, ok := req.Sampler.(censusGuide)
		if !ok {
			return nil, fmt.Errorf("request has no grammar mask")
		}
		e.guide = guide
		ids := censusReplay(e.tokens)
		return &ids, nil
	}
	st, err := e.inner.Submit(ctx, req)
	if err != nil {
		return nil, err
	}
	e.prompt = slices.Clone(req.Prompt)
	e.tokens = e.tokens[:0]
	return censusCapture{st, &e.tokens}, nil
}

type censusCapture struct {
	serve.Stream
	ids *[]int
}

func (s censusCapture) Next(ctx context.Context) (int, error) {
	id, err := s.Stream.Next(ctx)
	if err == nil {
		*s.ids = append(*s.ids, id)
	}
	return id, err
}

type censusReplay []int

func (s *censusReplay) Next(context.Context) (int, error) {
	if len(*s) == 0 {
		return 0, io.EOF
	}
	id := (*s)[0]
	*s = (*s)[1:]
	return id, nil
}

func censusCounts(t *testing.T, g censusGuide, ids []int, width int) []int {
	t.Helper()
	counts := make([]int, 0, len(ids))
	for i, id := range ids {
		mask := g.GuidedMask()
		if len(mask) != (width+31)/32 || id < 0 || id >= width || mask[id/32]&(1<<uint(id%32)) == 0 {
			t.Fatalf("generated token %d is outside the mask at position %d", id, i)
		}
		if rem := width % 32; rem != 0 && mask[len(mask)-1]>>uint(rem) != 0 {
			t.Fatal("mask includes IDs past the vocabulary")
		}
		count := 0
		for _, word := range mask {
			count += bits.OnesCount32(word)
		}
		if !g.TryAcceptGuidedToken(id) {
			t.Fatalf("guide rejected token %d allowed by its mask at position %d", id, i)
		}
		counts = append(counts, count)
	}
	return counts
}

func TestForcedTokenCensusControls(t *testing.T) {
	vocab := []string{"a", "ab", "b", "c", "\x00"}
	for _, tc := range []struct {
		literal string
		ids     []int
		want    []int
	}{
		{"ac", []int{0, 3, 4}, []int{1, 1, 1}},
		{"ab", []int{1, 4}, []int{2, 1}},
		{"ab", []int{0, 2, 4}, []int{2, 1, 1}},
	} {
		g, err := nlp.NewGrammarGuide(fmt.Sprintf("root ::= %q", tc.literal), vocab)
		if err != nil {
			t.Fatal(err)
		}
		got := censusCounts(t, g.Sampler(nil, 4).(censusGuide), tc.ids, len(vocab))
		if !slices.Equal(got, tc.want) {
			t.Fatalf("%q, IDs %v: got %v, want %v", tc.literal, tc.ids, got, tc.want)
		}
	}
}

// TestToolSchemaForcedTokenCensus prints per-position mask cardinalities
// for real generated IDs. Set GOAI_CENSUS_GGUF to a local chat checkpoint.
func TestToolSchemaForcedTokenCensus(t *testing.T) {
	path := os.Getenv("GOAI_CENSUS_GGUF")
	if path == "" {
		t.Skip("set GOAI_CENSUS_GGUF for the trained-model census")
	}
	args := []string{"-m", path, "--alias", "census", "-np", "1", "-c", "1024", "--no-mmproj", "--no-warmup", "--calibrate", "off", "--spec-type", "none"}
	if template := os.Getenv("GOAI_CENSUS_TEMPLATE"); template != "" {
		args = append(args, "--chat-template", template)
	}
	if device := os.Getenv("GOAI_CENSUS_DEVICE"); device != "" {
		args = append(args, "--device", device)
	}
	cfg, err := parseSettings(args, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := gguf.OpenRawModel(path, gguf.LoadMmap)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	model, release, _, err := loadServeModel(t.Context(), raw, path, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer release(true)
	e := &censusEngine{inner: model.Engine}
	model.Engine = e
	h, err := serve.New(model)
	if err != nil {
		t.Fatal(err)
	}
	type workload struct {
		Name    string
		Schema  json.RawMessage
		Prompts []string
	}
	var cases []workload
	data, err := os.ReadFile("testdata/forced_token_schemas.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &cases); err != nil {
		t.Fatal(err)
	}
	type reply struct {
		Choices []struct {
			Message struct{ Content string }
			Finish  string `json:"finish_reason"`
		}
		Usage struct {
			Completion int `json:"completion_tokens"`
		}
	}
	post := func(t *testing.T, body []byte) reply {
		t.Helper()
		w := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		h.ServeHTTP(w, req)
		var out reply
		if w.Code != http.StatusOK {
			t.Fatalf("HTTP %d: %s", w.Code, w.Body.String())
		}
		if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
			t.Fatal(err)
		}
		if len(out.Choices) != 1 {
			t.Fatal("expected one completion")
		}
		return out
	}
	for _, c := range cases {
		t.Run(c.Name, func(t *testing.T) {
			for i, prompt := range c.Prompts {
				for _, temp := range []float64{0, 0.7} {
					body, err := json.Marshal(map[string]any{
						"model": "census", "cache_prompt": false, "temperature": temp, "seed": 42, "max_tokens": 96,
						"messages":        []map[string]string{{"role": "user", "content": "Return the JSON arguments for " + c.Name + ". " + prompt}},
						"response_format": map[string]any{"type": "json_schema", "json_schema": map[string]any{"name": c.Name, "schema": c.Schema}},
					})
					if err != nil {
						t.Fatal(err)
					}
					e.replay = false
					out := post(t, body)
					ch := out.Choices[0]
					if len(e.tokens) == 0 || out.Usage.Completion != len(e.tokens) {
						t.Fatalf("invalid completion: finish=%q usage=%d captured=%d", ch.Finish, out.Usage.Completion, len(e.tokens))
					}
					e.replay = true
					shadow := post(t, body)
					if shadow.Choices[0] != ch || shadow.Usage != out.Usage || e.guide == nil {
						t.Fatal("replaying the original IDs changed the response")
					}
					counts := censusCounts(t, e.guide, e.tokens, model.Vocabulary)
					result, err := json.Marshal(struct {
						Schema              string  `json:"schema"`
						Prompt              int     `json:"prompt"`
						Temperature         float64 `json:"temperature"`
						Finish              string  `json:"finish"`
						EOS                 int     `json:"eos"`
						Content             string  `json:"content"`
						Input, IDs, Allowed []int
					}{c.Name, i, temp, ch.Finish, model.EOS[0], ch.Message.Content, e.prompt, e.tokens, counts})
					if err != nil {
						t.Fatal(err)
					}
					t.Logf("CENSUS %s", result)
					if ch.Finish == "stop" && !json.Valid([]byte(ch.Message.Content)) {
						t.Errorf("completed response is invalid JSON (prompt %d, temperature %g)", i, temp)
					}
				}
			}
		})
	}
}
