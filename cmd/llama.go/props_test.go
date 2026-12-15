package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
)

// GET /props, POST /props and GET /slots answer as llama-server b13171.
func TestPropsAndSlotsEndpoints(t *testing.T) {
	parse := func(args ...string) settings {
		t.Helper()
		cfg, err := parseSettings(append([]string{"-m", "fixture"}, args...), io.Discard, func(string) (string, bool) { return "", false })
		if err != nil {
			t.Fatal(err)
		}
		return cfg
	}
	meta := map[string]any{
		"tokenizer.ggml.tokens":       []any{"<s>", ",", "<|im_end|>"},
		"tokenizer.ggml.bos_token_id": uint32(1),
		"tokenizer.ggml.eos_token_id": uint32(2),
		"tokenizer.chat_template":     "{{ messages }}",
	}
	serveProps := func(cfg settings, active int) http.Handler {
		props := serverProperties{TotalSlots: 3, Context: 4096, active: func() int { return active }}
		props.describe(cfg, meta, "models/m.gguf", "m")
		return withProperties(http.NotFoundHandler(), props)
	}
	do := func(h http.Handler, method, path string) *httptest.ResponseRecorder {
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest(method, path, strings.NewReader("{}")))
		return w
	}

	h := serveProps(parse(), 2)
	var props map[string]any
	if err := json.Unmarshal(do(h, http.MethodGet, "/props").Body.Bytes(), &props); err != nil {
		t.Fatal(err)
	}
	for key, want := range map[string]any{
		"total_slots": 3.0, "model_alias": "m", "model_path": "models/m.gguf", "endpoint_slots": true,
		"endpoint_props": false, "endpoint_metrics": false, "chat_template": "{{ messages }}",
		"bos_token": ",", "eos_token": "<|im_end|>", "is_sleeping": false,
	} {
		if props[key] != want {
			t.Errorf("props %s = %v, want %v", key, props[key], want)
		}
	}
	if settings, _ := props["default_generation_settings"].(map[string]any); settings["n_ctx"] != 4096.0 {
		t.Errorf("default_generation_settings %v", props["default_generation_settings"])
	}
	if m, _ := props["modalities"].(map[string]any); m["vision"] != false || m["audio"] != false {
		t.Errorf("modalities %v", props["modalities"])
	}

	w := do(h, http.MethodPost, "/props")
	if w.Code != http.StatusNotImplemented || !strings.Contains(w.Body.String(), "Start it with `--props`") || !strings.Contains(w.Body.String(), "not_supported_error") {
		t.Errorf("POST /props without --props: %d %s", w.Code, w.Body)
	}
	if w := do(serveProps(parse("--props"), 0), http.MethodPost, "/props"); w.Code != http.StatusOK || strings.TrimSpace(w.Body.String()) != `{"success":true}` {
		t.Errorf("POST /props with --props: %d %s", w.Code, w.Body)
	}

	var slots []slotStatus
	if err := json.Unmarshal(do(h, http.MethodGet, "/slots").Body.Bytes(), &slots); err != nil {
		t.Fatal(err)
	}
	if len(slots) != 3 || !slots[0].IsProcessing || !slots[1].IsProcessing || slots[2].IsProcessing || slots[2].ID != 2 || slots[2].Context != 4096 {
		t.Errorf("slots %+v", slots)
	}
	if w := do(serveProps(parse("--no-slots"), 0), http.MethodGet, "/slots"); w.Code != http.StatusNotImplemented || !strings.Contains(w.Body.String(), "`--slots`") {
		t.Errorf("--no-slots: %d %s", w.Code, w.Body)
	}
	var family serverProperties
	family.describe(parse("--chat-template", "qwen3"), meta, "", "")
	if family.ChatTemplate != "" {
		t.Fatal("advertised the replaced GGUF template")
	}
	var fromFile serverProperties
	fromFile.describe(parse("--chat-template-file", writeTemplate(t, "{% for m in messages %}{{ m.content }}{% endfor %}")), meta, "", "")
	if !strings.HasPrefix(fromFile.ChatTemplate, "{% for m") {
		t.Errorf("chat template file not reported: %q", fromFile.ChatTemplate)
	}
}

func writeTemplate(t *testing.T, source string) string {
	t.Helper()
	path := t.TempDir() + "/template.jinja"
	if err := os.WriteFile(path, []byte(source), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

type blockingEmbedder struct{ entered, release chan struct{} }

func (e blockingEmbedder) Embed(context.Context, [][]int) ([][]float32, error) {
	e.entered <- struct{}{}
	<-e.release
	return [][]float32{{1}}, nil
}

// An embedding server's single slot is busy while a request is embedded.
func TestCountingEmbedder(t *testing.T) {
	inner := blockingEmbedder{make(chan struct{}), make(chan struct{})}
	e := &countingEmbedder{inner: inner}
	done := make(chan error)
	go func() { _, err := e.Embed(context.Background(), [][]int{{1}}); done <- err }()
	<-inner.entered
	if got := e.active.Load(); got != 1 {
		t.Fatalf("active during Embed = %d", got)
	}
	close(inner.release)
	if err := <-done; err != nil || e.active.Load() != 0 {
		t.Fatalf("after Embed: active %d, %v", e.active.Load(), err)
	}
}
