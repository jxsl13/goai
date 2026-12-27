package main

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp/serve"
)

func TestMMProjSettings(t *testing.T) {
	parse := func(env map[string]string, args ...string) (settings, error) {
		lookup := func(name string) (string, bool) { v, ok := env[name]; return v, ok }
		return parseSettings(append([]string{"-m", "fixture.gguf"}, args...), io.Discard, lookup)
	}
	for _, c := range []struct {
		env     map[string]string
		args    []string
		path    string
		offload bool
	}{
		{nil, nil, "", true},
		{nil, []string{"--mmproj", "p.gguf"}, "p.gguf", true},
		{nil, []string{"-mm", "p.gguf", "--no-mmproj-offload"}, "p.gguf", false},
		{nil, []string{"--mmproj", "p.gguf", "--no-mmproj"}, "", true},
		{map[string]string{"LLAMA_ARG_MMPROJ": "e.gguf", "LLAMA_ARG_MMPROJ_OFFLOAD": "false"}, nil, "e.gguf", false},
		{map[string]string{"LLAMA_ARG_MMPROJ": "e.gguf", "LLAMA_ARG_NO_MMPROJ": "1"}, nil, "", true},
	} {
		cfg, err := parse(c.env, c.args...)
		if err != nil || cfg.mmproj != c.path || cfg.mmprojOffload != c.offload || len(cfg.compatNotes) != 0 {
			t.Errorf("%v %v: path %q offload %v notes %q, %v", c.env, c.args, cfg.mmproj, cfg.mmprojOffload, cfg.compatNotes, err)
		}
	}
	if _, err := parse(nil, "--mmproj", "p.gguf", "-ngl", "0"); err != nil {
		t.Fatal(err)
	}
	if _, err := parse(nil, "--mmproj", "p.gguf", "--embedding"); err == nil || !strings.Contains(err.Error(), "--mmproj requires generation") {
		t.Errorf("embedding projector: %v", err)
	}
	cfg, err := parse(map[string]string{"LLAMA_ARG_MMPROJ_URL": "https://example.com/p.gguf"}, "--no-mmproj-auto")
	if err != nil || cfg.mmprojURL != "https://example.com/p.gguf" || cfg.mmprojAuto || len(cfg.compatNotes) != 0 {
		t.Errorf("--mmproj-url: %q auto %v notes %q, %v", cfg.mmprojURL, cfg.mmprojAuto, cfg.compatNotes, err)
	}
	if cfg, err := parse(nil, "-mmu", "https://example.com/p.gguf", "--no-mmproj"); err != nil || cfg.mmprojURL != "" || !cfg.noMMProj {
		t.Errorf("--no-mmproj after -mmu: %q %v, %v", cfg.mmprojURL, cfg.noMMProj, err)
	}
	if _, err := parse(nil, "--mmproj", "p.gguf", "--mmproj-url", "https://example.com/p.gguf"); err == nil {
		t.Error("accepted --mmproj with --mmproj-url")
	}
}

func TestProjectorPath(t *testing.T) {
	qwen := map[string]any{"general.architecture": "qwen35"}
	for _, c := range []struct {
		name string
		cfg  settings
		meta map[string]any
		want string
	}{
		{"explicit", settings{mmproj: "p.gguf"}, nil, "p.gguf"},
		{"local model", settings{mmprojAuto: true}, qwen, ""},
		{"auto off", func() settings { s := settings{}; s.modelSource.Repo = "o/m"; return s }(), qwen, ""},
		{"no-mmproj", func() settings { s := settings{mmprojAuto: true, noMMProj: true}; s.modelSource.Repo = "o/m"; return s }(), qwen, ""},
		{"other arch", func() settings { s := settings{mmprojAuto: true}; s.modelSource.Repo = "o/m"; return s }(), map[string]any{"general.architecture": "gemma3"}, ""},
	} {
		got, err := c.cfg.projectorPath(context.Background(), "model.gguf", c.meta)
		if err != nil || got != c.want {
			t.Errorf("%s: %q, %v; want %q", c.name, got, err, c.want)
		}
	}
}

// A -hf MLX folder carries its vision tower in safetensors, so gollama must
// not look for a GGUF projector next to it.
func TestProjectorPathSkipsMLXFolder(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"config.json", "model.safetensors"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("{}"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	cfg := settings{mmprojAuto: true}
	cfg.modelSource.Repo = "o/m"
	cfg.modelSource.Offline = true
	cfg.modelSource.Cache = t.TempDir()
	var log bytes.Buffer
	cfg.log = &serverLog{out: &log, config: logSettings{verbose: true}}
	got, err := cfg.projectorPath(t.Context(), dir, map[string]any{"general.architecture": "qwen35"})
	if err != nil || got != "" || log.Len() != 0 {
		t.Fatalf("projector %q, err %v, log %q", got, err, log.String())
	}
}

func TestBiasedSampler(t *testing.T) {
	logits := []float64{1, 3, 2}
	if got := (biasedSampler{nil, map[int]float32{2: 5, 9: 100, -1: 100}}).Sample(logits); got != 2 {
		t.Fatalf("biased greedy picked %d", got)
	}
	if got := (biasedSampler{nil, map[int]float32{1: float32(-1e30)}}).Sample([]float64{1, 3, 2}); got != 2 {
		t.Fatalf("masked greedy picked %d", got)
	}
}

func TestImageStream(t *testing.T) {
	s := &mediaStream{tokens: make(chan int, 4), done: make(chan struct{}), prompt: 9}
	s.tokens <- 7
	s.tokens <- 8
	close(s.done)
	ctx := context.Background()
	// Tokens queued before the end are delivered before EOF.
	for _, want := range []int{7, 8} {
		if got, err := s.Next(ctx); err != nil || got != want {
			t.Fatalf("Next = %d, %v; want %d", got, err, want)
		}
	}
	if _, err := s.Next(ctx); !errors.Is(err, io.EOF) || s.PromptTokens() != 9 {
		t.Fatalf("after the tokens: %v, prompt %d", err, s.PromptTokens())
	}
	failed := &mediaStream{tokens: make(chan int), done: make(chan struct{}), err: errors.New("boom")}
	close(failed.done)
	if _, err := failed.Next(ctx); err == nil || err.Error() != "boom" {
		t.Fatalf("failed stream: %v", err)
	}
	waiting := &mediaStream{tokens: make(chan int), done: make(chan struct{})}
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := waiting.Next(canceled); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled wait: %v", err)
	}
}

func TestImageAdmissionCancellation(t *testing.T) {
	e := &mediaEngine{slot: make(chan struct{}, 1)}
	e.slot <- struct{}{}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := e.SubmitImage(ctx, serve.ImageRequest{}); !errors.Is(err, context.Canceled) {
		t.Fatalf("queued request: %v", err)
	}
	<-e.slot
	e.closed = true
	if _, err := e.SubmitImage(context.Background(), serve.ImageRequest{}); err == nil {
		t.Fatal("closed engine admitted an image")
	}
	if len(e.slot) != 0 {
		t.Fatal("failed admission kept the image slot")
	}
}

func TestProjectorURLCache(t *testing.T) {
	payload := "GGUF" + strings.Repeat("x", 20)
	host := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "" {
			t.Error("sent repository credentials to a projector URL")
		}
		io.WriteString(w, payload)
	}))
	defer host.Close()
	cfg := settings{mmprojURL: host.URL + "/projector.gguf"}
	cfg.modelSource.Cache = t.TempDir()
	cfg.modelSource.Token = "test-token"
	first, err := cfg.projectorPath(t.Context(), "model.gguf", nil)
	if err != nil {
		t.Fatal(err)
	}
	if got, err := os.ReadFile(first); err != nil || string(got) != payload {
		t.Fatalf("projector download: %v, %q", err, got)
	}
	host.Close()
	cfg.modelSource.Offline = true
	if cached, err := cfg.projectorPath(t.Context(), "model.gguf", nil); err != nil || cached != first {
		t.Fatalf("offline projector: %q, %v", cached, err)
	}
}

func TestMediaPathSettings(t *testing.T) {
	parse := func(args ...string) (settings, error) {
		return parseSettings(append([]string{"-m", "fixture.gguf"}, args...), io.Discard, func(string) (string, bool) { return "", false })
	}
	dir := t.TempDir()
	if cfg, err := parse("--media-path", dir); err != nil || cfg.mediaPath != dir || len(cfg.compatNotes) != 0 {
		t.Fatalf("--media-path: %q %q, %v", cfg.mediaPath, cfg.compatNotes, err)
	}
	if cfg, err := parseSettings([]string{"-m", "f.gguf"}, io.Discard, func(k string) (string, bool) {
		return "1", k == "LLAMA_ARG_MEDIA_ALLOW_PRIVATE_URLS"
	}); err != nil || !cfg.mediaAllowPrivate || len(cfg.compatNotes) != 0 {
		t.Fatalf("LLAMA_ARG_MEDIA_ALLOW_PRIVATE_URLS: %v %q, %v", cfg.mediaAllowPrivate, cfg.compatNotes, err)
	}
	file := filepath.Join(dir, "x.png")
	if err := os.WriteFile(file, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{file, filepath.Join(dir, "missing")} {
		if _, err := parse("--media-path", path); err == nil || !strings.Contains(err.Error(), "not a directory") {
			t.Errorf("%s: %v", path, err)
		}
	}
}

func TestLocalAudioProjector(t *testing.T) {
	dir := t.TempDir()
	model := filepath.Join(dir, "asr.gguf")
	meta := map[string]any{"general.architecture": "qwen3vl", "general.name": "Qwen3-ASR-0.6B"}
	cfg := settings{mmprojAuto: true}
	for _, name := range []string{"mmproj-Other-BF16.gguf", "mmproj-Qwen3-ASR-0.6B-BF16.gguf"} {
		if err := os.WriteFile(filepath.Join(dir, name), nil, 0600); err != nil {
			t.Fatal(err)
		}
	}
	got, err := cfg.projectorPath(t.Context(), model, meta)
	if err != nil || got != filepath.Join(dir, "mmproj-Qwen3-ASR-0.6B-BF16.gguf") {
		t.Fatal(got, err)
	}
	if err := os.WriteFile(filepath.Join(dir, "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf"), nil, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := cfg.projectorPath(t.Context(), model, meta); err == nil {
		t.Fatal("ambiguous projector accepted")
	}
	cfg.noMMProj = true
	if got, err := cfg.projectorPath(t.Context(), model, meta); err != nil || got != "" {
		t.Fatal(got, err)
	}
}

func TestAudioAdmissionLimit(t *testing.T) {
	e := &mediaEngine{context: 14}
	if _, err := e.SubmitAudio(t.Context(), serve.AudioRequest{Samples: make([]float32, 16000), Suffix: []int{1}}); !errors.Is(err, serve.ErrInvalidRequest) {
		t.Fatal(err)
	}
}
