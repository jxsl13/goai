package main

import (
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"testing"
)

func noEnvironment(string) (string, bool) { return "", false }

func TestLlamaServerFlags(t *testing.T) {
	env := map[string]string{
		"LLAMA_ARG_MODEL": "env.gguf", "LLAMA_ARG_ALIAS": "one,two,one",
		"LLAMA_ARG_CTX_SIZE": "8192", "LLAMA_ARG_PORT": "1234", "LLAMA_ARG_N_PARALLEL": "4",
	}
	cfg, err := parseSettings([]string{"-m", "cli.gguf", "--host", "::1", "--port", "9931", "-ngl", "all"}, io.Discard,
		func(key string) (string, bool) { v, ok := env[key]; return v, ok })
	if err != nil {
		t.Fatal(err)
	}
	if network, address := cfg.listenAddress(); network != "tcp" || address != "[::1]:9931" {
		t.Fatalf("listen: %q %q", network, address)
	}
	if cfg.modelSource.Path != "cli.gguf" || !slices.Equal(cfg.aliases, []string{"one", "two"}) {
		t.Fatalf("model %q, aliases %v", cfg.modelSource.Path, cfg.aliases)
	}
	if capacity, err := cfg.generationCapacity("qwen3", 32768); err != nil || capacity != (generationCapacity{slots: 4, context: 2048}) {
		t.Fatalf("contiguous context: %+v, %v", capacity, err)
	}

	cfg, err = parseSettings([]string{"-m", "cli.gguf", "-np", "4", "-c", "1000", "-kvu", "--kv-unified-per-slot", "600", "--host", "/tmp/llama.sock"}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	if network, address := cfg.listenAddress(); network != "unix" || address != "/tmp/llama.sock" {
		t.Fatalf("listen: %q %q", network, address)
	}
	want := generationCapacity{slots: 4, context: 600, poolTokens: 1000}
	if capacity, err := cfg.generationCapacity("llama", 2048); err != nil || capacity != want {
		t.Fatalf("unified context: %+v, %v", capacity, err)
	}

	for _, args := range [][]string{{"--listen", ":8000"}, {"--parallel", "0"}, {"--kv-unified-per-slot", "30"}, {"--port", "65536"}} {
		if _, err := parseSettings(append([]string{"-m", "fixture"}, args...), io.Discard, noEnvironment); err == nil {
			t.Fatalf("accepted invalid flags %v", args)
		}
	}
}

func TestLlamaServerPrefixAndAPIKey(t *testing.T) {
	cfg, err := parseSettings([]string{"-m", "fixture", "--api-prefix", "/local", "--api-key", "example"}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) })
	mux.HandleFunc("GET /v1/models", func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) })
	handler := cfg.wrapHandler(mux)
	for _, tc := range []struct {
		path, key string
		code      int
	}{
		{"/health", "", 404}, {"/local/health", "", 200},
		{"/local/v1/models", "", 401}, {"/local/v1/models", "Bearer other", 401},
		{"/local/v1/models", "Bearer example", 200},
	} {
		req := httptest.NewRequest(http.MethodGet, tc.path, nil)
		req.Header.Set("Authorization", tc.key)
		got := httptest.NewRecorder()
		handler.ServeHTTP(got, req)
		if got.Code != tc.code {
			t.Fatalf("%s: got HTTP %d want %d", tc.path, got.Code, tc.code)
		}
	}
}

func TestNormalizeEmbeddingOrders(t *testing.T) {
	for _, tc := range []struct {
		order int
		want  []float32
	}{
		{-1, []float32{3, -4}},
		{0, []float32{24570, -32760}},
		{1, []float32{3.0 / 7, -4.0 / 7}},
		{2, []float32{0.6, -0.8}},
	} {
		got := []float32{3, -4}
		normalizeEmbedding(got, tc.order)
		if !slices.Equal(got, tc.want) {
			t.Fatalf("order %d: got %v want %v", tc.order, got, tc.want)
		}
	}
}
