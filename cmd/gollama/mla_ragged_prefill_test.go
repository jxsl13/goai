//go:build darwin && cgo

package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp/serve"
)

// A fresh paged cache can sample token -1 after growing through a
// sequence of uneven prefills on M2 Pro. Run with the DeepSeek-V2-Lite
// Q4_K_M checkpoint and -count=1 to exercise real Metal scratch reuse.
func TestMetalRaggedDeepSeekPrefill(t *testing.T) {
	path := os.Getenv("GOAI_BENCH_DEEPSEEK_GGUF")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_BENCH_DEEPSEEK_GGUF")
	}
	cfg, err := parseSettings([]string{"-m", path, "--alias", "test", "-np", "1", "-c", "8192",
		"--calibrate", "off", "--no-cache-prompt", "--spec-type", "none"}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	cfg.log = &serverLog{out: io.Discard}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	model, release, props, err := loadServeModel(t.Context(), raw, path, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer release(false)
	if props.Plan == nil || props.Plan.PoolTokens == 0 {
		t.Fatal("expected a paged Metal KV pool")
	}
	handler, err := serve.New(model)
	if err != nil {
		t.Fatal(err)
	}
	complete := func(ids []int, count int) {
		t.Helper()
		payload, err := json.Marshal(map[string]any{"model": "test", "prompt": ids, "max_tokens": count,
			"temperature": 0, "ignore_eos": true, "cache_prompt": false})
		if err != nil {
			t.Fatal(err)
		}
		response := httptest.NewRecorder()
		handler.ServeHTTP(response, httptest.NewRequest(http.MethodPost, "/v1/completions", bytes.NewReader(payload)))
		if response.Code != http.StatusOK {
			t.Fatalf("%d-token prompt: HTTP %d: %s", len(ids), response.Code, response.Body.String())
		}
		var result struct {
			Usage struct {
				Prompt     int `json:"prompt_tokens"`
				Completion int `json:"completion_tokens"`
				Details    struct {
					Cached int `json:"cached_tokens"`
				} `json:"prompt_tokens_details"`
			} `json:"usage"`
		}
		if err := json.Unmarshal(response.Body.Bytes(), &result); err != nil {
			t.Fatal(err)
		}
		u := result.Usage
		if u.Prompt != len(ids) || u.Completion != count || u.Details.Cached != 0 {
			t.Fatalf("%d-token prompt returned usage %+v", len(ids), u)
		}
	}
	var text strings.Builder
	for i := 0; i < 32; i++ {
		fmt.Fprintf(&text, "Report %d. A public library shares books between local branches and runs free training sessions. The board is comparing ways to improve access without increasing fixed costs.\n", i)
	}
	ids := model.Tokenizer.Encode(text.String())
	if model.BOS != nil {
		ids = append([]int{*model.BOS}, ids...)
	}
	if len(ids) < 512 {
		t.Fatalf("short tokenized report: %d", len(ids))
	}
	complete(ids[:96], 8)
	sizes := []int{257, 281, 303, 327, 353, 377, 393, 401, 417, 441, 449, 457, 473, 489, 505, 511}
	for round := 0; round < 2; round++ {
		for _, n := range sizes {
			prompt := ids[:n]
			if round == 1 {
				prompt = make([]int, n)
				for j := range prompt {
					prompt[j] = 1000 + (1301+13*n+17*j)%8192
				}
			}
			complete(prompt, 3)
		}
	}
}
