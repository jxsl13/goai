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
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp/serve"
)

func deepSeekPrefillProbe(t *testing.T, context int) (serve.Config, func([]int, int)) {
	t.Helper()
	path := os.Getenv("GOAI_BENCH_DEEPSEEK_GGUF")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_BENCH_DEEPSEEK_GGUF")
	}
	cfg, err := parseSettings([]string{"-m", path, "--alias", "test", "-np", "1", "-c", fmt.Sprint(context),
		"--calibrate", "off", "--no-cache-prompt", "--spec-type", "none"}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	cfg.log = &serverLog{out: io.Discard}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = raw.Close() })
	model, release, props, err := loadServeModel(t.Context(), raw, path, cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { release(false) })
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
	return model, complete
}

// A fresh paged cache can sample token -1 after growing through a
// sequence of uneven prefills on M2 Pro. Run with the DeepSeek-V2-Lite
// Q4_K_M checkpoint and -count=1 to exercise real Metal scratch reuse.
func TestMetalRaggedDeepSeekPrefill(t *testing.T) {
	model, complete := deepSeekPrefillProbe(t, 8192)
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

// Warm the paged server with the report workload before crossing the first
// 512-row chunk that fits fewer than 32 queries in the 16 MiB score buffer.
func TestMetalLongDeepSeekPrefill(t *testing.T) {
	model, complete := deepSeekPrefillProbe(t, 25088)
	complete(deepSeekReport(t, model, 512)[:96], 8)
	for _, n := range []int{64, 512, 2048, 6144} {
		complete(deepSeekReport(t, model, n), 8)
	}
	complete(slices.Repeat(deepSeekReport(t, model, 6144), 4), 8)
}

func deepSeekReport(t *testing.T, model serve.Config, n int) []int {
	t.Helper()
	const paragraph = "A regional library network exchanges books, magazines, and teaching kits. " +
		"Analysts record circulation, delivery time, travel distance, and the number " +
		"of library visits. They compare two routes and report their observations " +
		"each week. Branches keep a copy of the transfer log so staff can check " +
		"delivery dates and plan their collections. "
	text := fmt.Sprintf("Report %d, route 1, branch 0. ", n) + strings.Repeat(paragraph, 1+n/32)
	ids := model.Tokenizer.Encode(text)
	if model.BOS != nil {
		ids = append([]int{*model.BOS}, ids...)
	}
	if len(ids) < n {
		t.Fatalf("report tokenized to %d IDs, want at least %d", len(ids), n)
	}
	return ids[:n]
}

// Reuse one process and grow prefixes of the same 6,144-token report.
// The order exercises the Q8 FFN down projection after shorter requests.
func TestMetalDeepSeekQ8Prefill(t *testing.T) {
	model, complete := deepSeekPrefillProbe(t, 8192)
	complete(deepSeekReport(t, model, 512)[:96], 8)
	ids := deepSeekReport(t, model, 6144)
	for _, n := range []int{64, 512, 2048, 6144} {
		complete(ids[:n], 8)
	}
}
