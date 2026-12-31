package main

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"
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

// Check the actual embedding slot, including release on an encoder error.
func TestEmbeddingSlotStatus(t *testing.T) {
	e := &embeddingEngine{width: 1, slot: make(chan struct{}, 1), pooling: lastPool}
	h := withProperties(http.NotFoundHandler(), serverProperties{TotalSlots: 1, EndpointSlots: true, active: func() int { return e.metrics().Running }})
	check := func(busy bool) {
		t.Helper()
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/slots", nil))
		var slots []slotStatus
		if err := json.Unmarshal(w.Body.Bytes(), &slots); err != nil || len(slots) != 1 || slots[0].IsProcessing != busy {
			t.Fatalf("want busy=%t, got %s", busy, w.Body)
		}
	}
	for _, failure := range []error{nil, io.ErrUnexpectedEOF} {
		e.lastOnly = func([][]int) ([][]float32, error) {
			check(true)
			return [][]float32{{1}}, failure
		}
		check(false)
		if _, err := e.Embed(t.Context(), [][]int{{1}}); err != failure {
			t.Fatal(err)
		}
		check(false)
	}
}

func TestCachedProbeDuration(t *testing.T) {
	s := startupPlan{Source: "cache", Measurement: 17 * time.Second}
	var log strings.Builder
	s.print(&log, "test")
	if !strings.Contains(log.String(), "calibration cache (original probe 17s)") || s.props().Plan.CalibrationMS != 17000 {
		t.Fatal(log.String())
	}
}
