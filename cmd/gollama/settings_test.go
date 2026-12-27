package main

import (
	"flag"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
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
	if cfg.parallel != 4 || cfg.totalContext != 8192 || !cfg.userSet["parallel"] || !cfg.userSet["ctx-size"] {
		t.Fatalf("explicit parallel or context settings were lost: %+v", cfg)
	}

	cfg, err = parseSettings([]string{"-m", "cli.gguf", "-np", "4", "-c", "1000", "-kvu", "--kv-unified-per-slot", "600", "--host", "/tmp/llama.sock"}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	if network, address := cfg.listenAddress(); network != "unix" || address != "/tmp/llama.sock" {
		t.Fatalf("listen: %q %q", network, address)
	}
	if cfg.parallel != 4 || cfg.totalContext != 1000 || cfg.slotContext != 600 || !cfg.unifiedKV || !cfg.userSet["kv-unified"] {
		t.Fatalf("explicit shared-context settings were lost: %+v", cfg)
	}

	for _, args := range [][]string{{"--listen", ":8000"}, {"--parallel", "0"}, {"--kv-unified-per-slot", "-30"}, {"--port", "65536"}} {
		if _, err := parseSettings(append([]string{"-m", "fixture"}, args...), io.Discard, noEnvironment); err == nil {
			t.Fatalf("accepted invalid flags %v", args)
		}
	}
}

func TestLlamaServerThreads(t *testing.T) {
	for _, tc := range []struct {
		name, env string
		flags     []string
		want      int
	}{
		{name: "automatic", want: -1},
		{name: "environment", env: "4", want: 4},
		{name: "long override", env: "4", flags: []string{"--threads", "2"}, want: 2},
		{name: "short override", env: "4", flags: []string{"-t", "8"}, want: 8},
		{name: "restore runtime default", env: "4", flags: []string{"-t", "-1"}, want: -1},
		{name: "zero rejected", env: "0"},
		{name: "negative rejected", flags: []string{"-t", "-2"}},
		{name: "runtime overflow rejected", flags: []string{"-t", "4294967300"}},
		{name: "bad environment", env: "many"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := parseSettings(append([]string{"-m", "fixture"}, tc.flags...), io.Discard,
				func(key string) (string, bool) { return tc.env, key == "LLAMA_ARG_THREADS" && tc.env != "" })
			if tc.want == 0 {
				if err == nil {
					t.Fatal("accepted invalid thread count")
				}
				return
			}
			if err != nil || cfg.threads != tc.want {
				t.Fatalf("threads = %d, err = %v, want %d", cfg.threads, err, tc.want)
			}
		})
	}
}

func TestLlamaServerTimeout(t *testing.T) {
	for _, tc := range []struct {
		name, env string
		flags     []string
		want      time.Duration
		invalid   bool
	}{
		{name: "default", want: time.Hour},
		{name: "environment", env: "20", want: 20 * time.Second},
		{name: "short flag overrides environment", env: "20", flags: []string{"-to", "5"}, want: 5 * time.Second},
		{name: "long flag disables timeouts", env: "20", flags: []string{"--timeout", "0"}},
		{name: "negative", flags: []string{"--timeout", "-1"}, invalid: true},
		{name: "duration overflow", env: "9223372037", invalid: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := parseSettings(append([]string{"-m", "fixture"}, tc.flags...), io.Discard,
				func(key string) (string, bool) { return tc.env, key == "LLAMA_ARG_TIMEOUT" && tc.env != "" })
			if (err != nil) != tc.invalid || cfg.httpTimeout != tc.want {
				t.Fatalf("timeout = %s, err = %v, want %s (invalid %t)", cfg.httpTimeout, err, tc.want, tc.invalid)
			}
		})
	}
}

func TestLlamaServerPrefixAndAPIKey(t *testing.T) {
	cfg, err := parseSettings([]string{"-m", "fixture", "--api-prefix", "/local", "--api-key", "example"}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) })
	mux.HandleFunc("GET /v1/health", func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) })
	mux.HandleFunc("POST /tokenize", func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) })
	mux.HandleFunc("GET /v1/models", func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) })
	handler := cfg.wrapHandler(mux)
	for _, tc := range []struct {
		path, key string
		code      int
	}{
		{"/health", "", 404}, {"/local/health", "", 200}, {"/local/v1/health", "", 200}, {"/local/tokenize", "", 401},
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
	for key, code := range map[string]int{"example": 200, "other": 401, "Bearer example": 401} {
		req := httptest.NewRequest(http.MethodGet, "/local/v1/models", nil)
		req.Header.Set("X-Api-Key", key)
		got := httptest.NewRecorder()
		handler.ServeHTTP(got, req)
		if got.Code != code {
			t.Errorf("X-Api-Key %q: HTTP %d, want %d", key, got.Code, code)
		}
	}
}

func TestLlamaServerMetricsFlag(t *testing.T) {
	for _, tc := range []struct {
		name, env string
		flags     []string
		enabled   bool
	}{
		{name: "disabled by default"},
		{name: "flag enables", flags: []string{"--metrics"}, enabled: true},
		{name: "environment enables", env: "1", enabled: true},
		{name: "flag overrides environment", env: "1", flags: []string{"--metrics=false"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := parseSettings(append([]string{"-m", "fixture"}, tc.flags...), io.Discard,
				func(key string) (string, bool) { return tc.env, key == "LLAMA_ARG_ENDPOINT_METRICS" && tc.env != "" })
			if err != nil || cfg.metrics != tc.enabled {
				t.Fatalf("metrics = %t, err = %v, want %t", cfg.metrics, err, tc.enabled)
			}
		})
	}
}

func TestLlamaServerAPIKeySources(t *testing.T) {
	dir := t.TempDir()
	first, second := filepath.Join(dir, "first"), filepath.Join(dir, "second")
	if err := os.WriteFile(first, []byte("# Comment with CRLF\r\n\r\nfile-one\r\n"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(second, []byte("file-two"), 0600); err != nil {
		t.Fatal(err)
	}
	env := map[string]string{
		"LLAMA_API_KEY":          "env-one,env-two",
		"LLAMA_ARG_API_KEY_FILE": second,
	}
	lookup := func(key string) (string, bool) { value, ok := env[key]; return value, ok }
	for _, tc := range []struct {
		name                  string
		flags, accept, reject []string
	}{
		{
			name:   "environment",
			accept: []string{"env-one", "env-two", "file-two"},
			reject: []string{"file-one", "env"},
		},
		{
			name: "repeated options override environment",
			flags: []string{"--api-key", "flag-one,flag-two", "--api-key", `"flag,three"`,
				"--api-key-file", first, "--api-key-file", second},
			accept: []string{"flag-one", "flag-two", "flag,three", "file-one", "file-two"},
			reject: []string{"env-one", "# Comment with CRLF", "file"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := parseSettings(append([]string{"-m", "fixture"}, tc.flags...), io.Discard, lookup)
			if err != nil {
				t.Fatal(err)
			}
			for _, key := range tc.accept {
				if !cfg.keys.accepts("bEaReR " + key) {
					t.Errorf("rejected test credential %q", key)
				}
			}
			for _, key := range tc.reject {
				if cfg.keys.accepts("Bearer "+key) || cfg.keys.accepts("Basic "+key) {
					t.Errorf("accepted unexpected test credential %q", key)
				}
			}
		})
	}
}

func TestLlamaServerInvalidAPIKeySources(t *testing.T) {
	dir := t.TempDir()
	empty := filepath.Join(dir, "comments-only")
	if err := os.WriteFile(empty, []byte("# No credentials\n\n"), 0600); err != nil {
		t.Fatal(err)
	}
	for _, opts := range [][]string{
		{"--api-key-file", ""},
		{"--api-key-file", filepath.Join(dir, "missing")},
		{"--api-key-file", empty},
		{"--api-key-file", dir},
		{"--api-key", ","},
		{"--api-key", `"unterminated`},
	} {
		if _, err := parseSettings(append([]string{"-m", "fixture"}, opts...), io.Discard, noEnvironment); err == nil {
			t.Errorf("accepted invalid test configuration %q", opts)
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

func TestLlamaServerGenerationFlags(t *testing.T) {
	env := map[string]string{
		"LLAMA_ARG_TEMPERATURE": "0.9",
		"LLAMA_ARG_N_PREDICT":   "100",
		"LLAMA_ARG_MIN_P":       "0.1",
	}
	cfg, err := parseSettings([]string{"-m", "fixture", "--temperature", "0", "-n", "5", "-s", "9", "--top-k", "5",
		"--top-p", "0.75", "--repeat-penalty", "1.1", "--frequency-penalty", "0.1", "--presence-penalty", "0.2"}, io.Discard,
		func(key string) (string, bool) { v, ok := env[key]; return v, ok })
	if err != nil {
		t.Fatal(err)
	}
	g := cfg.generation
	if g.MaxTokens != 5 || g.Seed == nil || *g.Seed != 9 {
		t.Fatalf("generation budget and seed: %+v", g)
	}
	s := nlp.NewSampler(*g.Seed, g.SamplerOptions...)
	if s.Temperature != 0 || s.TopK != 5 || s.TopP != 0.75 || s.MinP != 0.1 ||
		s.RepeatPenalty != 1.1 || s.FreqPenalty != 0.1 || s.PresencePenalty != 0.2 || g.RepeatLastN == nil || *g.RepeatLastN != 64 {
		t.Fatalf("generation flags did not configure sampler: %+v", s)
	}
	for _, args := range [][]string{{"--temp", "NaN"}, {"--top-k", "-1"}, {"--min-p", "2"}, {"-n", "-2"}, {"-s", "-2"}} {
		if _, err := parseSettings(append([]string{"-m", "fixture"}, args...), io.Discard, noEnvironment); err == nil {
			t.Fatalf("accepted invalid generation flags %v", args)
		}
	}
}

func TestLlamaServerMirostatFlags(t *testing.T) {
	cfg, err := parseSettings([]string{"-m", "fixture", "--mirostat", "2",
		"--mirostat-lr", "0", "--mirostat-ent", "3.5"}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	g := cfg.generation
	if g.Mirostat != 2 || *g.MirostatEta != 0 || *g.MirostatTau != 3.5 {
		t.Fatalf("unexpected Mirostat configuration: %+v", g)
	}
	for _, args := range [][]string{{"--mirostat-lr", "-1"}, {"--mirostat-ent", "NaN"}} {
		if _, err := parseSettings(append([]string{"-m", "fixture"}, args...), io.Discard, noEnvironment); err == nil {
			t.Fatalf("accepted invalid Mirostat flags %v", args)
		}
	}
}

func TestCachePromptAndEOSFlags(t *testing.T) {
	for _, spec := range []struct {
		name   string
		extra  []string
		env    string
		cache  bool
		ignore bool
	}{
		{name: "default", cache: true},
		{name: "env disabled", env: "false"},
		{name: "disable flag overrides env", env: "true", extra: []string{"--no-cache-prompt", "--ignore-eos"}, ignore: true},
		{name: "enable flag overrides env", env: "false", extra: []string{"--cache-prompt"}, cache: true},
		{name: "last flag wins", extra: []string{"--no-cache-prompt", "--cache-prompt"}, cache: true},
	} {
		t.Run(spec.name, func(t *testing.T) {
			cfg, err := parseSettings(append([]string{"-m", "cli.gguf"}, spec.extra...), io.Discard,
				func(key string) (string, bool) { return spec.env, key == "LLAMA_ARG_CACHE_PROMPT" && spec.env != "" })
			if err != nil || cfg.cachePrompt != spec.cache || cfg.generation.IgnoreEOS != spec.ignore {
				t.Fatalf("cache=%v ignoreEOS=%v err=%v", cfg.cachePrompt, cfg.generation.IgnoreEOS, err)
			}
		})
	}
}

func TestLlamaServerReasoningFlag(t *testing.T) {
	env := func(key string) (string, bool) { return "on", key == "LLAMA_ARG_REASONING" }
	for _, tc := range []struct {
		name string
		args []string
		want *bool
	}{
		{"environment", nil, new(true)},
		{"short flag", []string{"-rea", "off"}, new(false)},
		{"auto overrides environment", []string{"--reasoning", "auto"}, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := parseSettings(append([]string{"-m", "fixture"}, tc.args...), io.Discard, env)
			if err != nil {
				t.Fatal(err)
			}
			got := cfg.generation.EnableThinking
			if (got == nil) != (tc.want == nil) || got != nil && *got != *tc.want {
				t.Fatalf("thinking mode %v, want %v", got, tc.want)
			}
		})
	}
	if _, err := parseSettings([]string{"-m", "fixture", "--reasoning", "maybe"}, io.Discard, noEnvironment); err == nil {
		t.Fatal("accepted invalid reasoning mode")
	}
}

func TestLlamaServerThinkingDefaultUsesTemplateCapabilities(t *testing.T) {
	qwen, err := nlp.NewChatTemplate("qwen35")
	if err != nil {
		t.Fatal(err)
	}
	llama, err := nlp.NewChatTemplate("llama3")
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name, mode string
		template   *nlp.ChatTemplate
		want       *bool
	}{
		{"auto enables supported template", "auto", qwen, new(true)},
		{"off disables supported template", "off", qwen, new(false)},
		{"on enables supported template", "on", qwen, new(true)},
		{"auto leaves unsupported template unchanged", "auto", llama, nil},
		{"on leaves unsupported template unchanged", "on", llama, nil},
		{"text only", "on", nil, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := parseSettings([]string{"-m", "fixture", "--reasoning", tc.mode}, io.Discard, noEnvironment)
			if err != nil {
				t.Fatal(err)
			}
			got := cfg.thinkingDefault(tc.template)
			switch {
			case tc.want == nil:
				if got != nil {
					t.Fatalf("got thinking %t, want template default", *got)
				}
			case got == nil:
				t.Fatalf("got template default, want thinking %t", *tc.want)
			case *got != *tc.want:
				t.Fatalf("got thinking %t, want %t", *got, *tc.want)
			}
		})
	}
}

func TestLlamaServerLoadMode(t *testing.T) {
	env := func(key string) (string, bool) { return "none", key == "LLAMA_ARG_LOAD_MODE" }
	for _, tc := range []struct {
		name string
		args []string
		mode gguf.LoadMode
	}{
		{"environment", nil, gguf.LoadBuffered},
		{"long flag", []string{"--load-mode", "mmap"}, gguf.LoadMmap},
		{"legacy", []string{"--mmap"}, gguf.LoadMmap},
		{"legacy negated", []string{"--mmap", "--no-mmap"}, gguf.LoadBuffered},
		{"legacy false", []string{"--no-mmap=false"}, gguf.LoadMmap},
		{"last mode wins", []string{"--no-mmap", "-lm", "mmap"}, gguf.LoadMmap},
		{"last legacy wins", []string{"-lm", "mmap", "--no-mmap"}, gguf.LoadBuffered},
		{"short flag", []string{"-lm", "auto"}, gguf.LoadAuto},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := parseSettings(append([]string{"-m", "test.gguf"}, tc.args...), io.Discard, env)
			if err != nil {
				t.Fatal(err)
			}
			if cfg.loadMode != tc.mode {
				t.Fatalf("load mode=%v, want %v", cfg.loadMode, tc.mode)
			}
		})
	}
	if _, err := parseSettings([]string{"-m", "test.gguf", "--load-mode", "invalid"}, io.Discard, noEnvironment); err == nil {
		t.Fatal("accepted an invalid load mode")
	}
}

func TestLegacyMappingEnvironment(t *testing.T) {
	env := func(key string) (string, bool) { return "off", key == "LLAMA_ARG_MMAP" }
	cfg, err := parseSettings([]string{"-m", "test.gguf"}, io.Discard, env)
	if err != nil || cfg.loadMode != gguf.LoadBuffered {
		t.Fatalf("mode=%v, err=%v", cfg.loadMode, err)
	}
	cfg, err = parseSettings([]string{"-m", "test.gguf", "--mmap", "-dt", "0.1", "-dio"}, io.Discard, env)
	if err != nil || cfg.loadMode != gguf.LoadMmap || len(cfg.compatNotes) != 2 {
		t.Fatalf("mode=%v, notes=%v, err=%v", cfg.loadMode, cfg.compatNotes, err)
	}
	if _, err := parseSettings([]string{"-m", "test.gguf", "--mlock"}, io.Discard, noEnvironment); err == nil || !strings.Contains(err.Error(), "locked model pages") {
		t.Fatalf("mlock error=%v", err)
	}
}

func TestLlamaServerNumericFullOffload(t *testing.T) {
	meta := map[string]any{"general.architecture": "qwen3", "qwen3.block_count": uint32(36)}
	env := func(key string) (string, bool) { return "99", key == "LLAMA_ARG_N_GPU_LAYERS" }
	for _, tc := range []struct {
		name       string
		args       []string
		wantLayers int
		wantFit    bool
	}{
		{"environment", nil, 99, true},
		{"exact full offload", []string{"-ngl", "37"}, 37, true},
		{"blocks without output", []string{"--gpu-layers", "36"}, 36, false},
		{"all overrides environment", []string{"--n-gpu-layers", "all"}, 0, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := parseSettings(append([]string{"-m", "fixture"}, tc.args...), io.Discard, env)
			if err != nil {
				t.Fatal(err)
			}
			if cfg.gpuLayers != tc.wantLayers {
				t.Fatalf("gpuLayers = %d, want %d", cfg.gpuLayers, tc.wantLayers)
			}
			if err := cfg.validateOffload(meta); (err == nil) != tc.wantFit {
				t.Fatalf("validateOffload = %v, want fit %t", err, tc.wantFit)
			}
		})
	}
	if err := (settings{gpuLayers: 99}).validateOffload(nil); err == nil {
		t.Fatal("numeric offload accepted without a checkpoint block count")
	}
	cfg, err := parseSettings([]string{"-m", "fixture", "-ngl", "0"}, io.Discard, env)
	if err != nil || !cfg.cpuOnly || cfg.gpuLayers != 0 {
		t.Fatalf("CPU-only override: %+v, %v", cfg, err)
	}
}

func TestReasoningFormatSetting(t *testing.T) {
	for _, c := range []struct {
		args []string
		env  map[string]string
		want string
	}{
		{nil, nil, "auto"},
		{[]string{"--reasoning-format", "none"}, nil, "none"},
		{nil, map[string]string{"LLAMA_ARG_THINK": "deepseek-legacy"}, "deepseek-legacy"},
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture.gguf"}, c.args...), io.Discard, func(name string) (string, bool) {
			v, ok := c.env[name]
			return v, ok
		})
		if err != nil || cfg.generation.ReasoningFormat != c.want {
			t.Errorf("%v %v: %q, %v, want %q", c.args, c.env, cfg.generation.ReasoningFormat, err, c.want)
		}
	}
	if _, err := parseSettings([]string{"-m", "fixture.gguf", "--reasoning-format", "markdown"}, io.Discard, noEnvironment); err == nil {
		t.Error("accepted --reasoning-format markdown")
	}
}

func TestReasoningEffortSetting(t *testing.T) {
	for _, c := range []struct {
		args []string
		env  map[string]string
		want string
	}{
		{nil, nil, ""},
		{[]string{"--reasoning-effort", "default"}, nil, ""},
		{[]string{"--reasoning-effort", "low"}, nil, "low"},
		{nil, map[string]string{"LLAMA_ARG_REASONING_EFFORT": "xhigh"}, "xhigh"},
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture.gguf"}, c.args...), io.Discard, func(name string) (string, bool) {
			v, ok := c.env[name]
			return v, ok
		})
		if err != nil || cfg.generation.ReasoningEffort != c.want || len(cfg.compatNotes) != 0 {
			t.Errorf("%v %v: %q, %v, notes %q; want %q", c.args, c.env, cfg.generation.ReasoningEffort, err, cfg.compatNotes, c.want)
		}
	}
}

func TestPrefillAssistantSetting(t *testing.T) {
	for args, want := range map[string]bool{
		"":                          false,
		"--no-prefill-assistant":    true,
		"--prefill-assistant=false": true,
		"--no-prefill-assistant --prefill-assistant": false,
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture.gguf"}, strings.Fields(args)...), io.Discard, noEnvironment)
		if err != nil || cfg.generation.NoAssistantPrefill != want || len(cfg.compatNotes) != 0 {
			t.Errorf("%q: NoAssistantPrefill %v, %v, notes %q; want %v", args, cfg.generation.NoAssistantPrefill, err, cfg.compatNotes, want)
		}
	}
}

func TestSkipChatParsingSetting(t *testing.T) {
	for _, c := range []struct {
		args []string
		env  map[string]string
		want bool
	}{
		{nil, nil, false},
		{[]string{"--skip-chat-parsing"}, nil, true},
		{[]string{"--skip-chat-parsing", "--no-skip-chat-parsing"}, nil, false},
		{nil, map[string]string{"LLAMA_ARG_SKIP_CHAT_PARSING": "1"}, true},
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture.gguf"}, c.args...), io.Discard, func(name string) (string, bool) {
			v, ok := c.env[name]
			return v, ok
		})
		if err != nil || cfg.generation.SkipChatParsing != c.want || len(cfg.compatNotes) != 0 {
			t.Errorf("%v %v: %v, %v, notes %q; want %v", c.args, c.env, cfg.generation.SkipChatParsing, err, cfg.compatNotes, c.want)
		}
	}
}

// A negated flag on the command line wins over the environment variable of
// its positive option, for every flag pair.
func TestNegatedFlagBeatsEnvironment(t *testing.T) {
	env := map[string]string{"LLAMA_ARG_SKIP_CHAT_PARSING": "1", "LLAMA_ARG_KV_UNIFIED": "1"}
	lookup := func(name string) (string, bool) { v, ok := env[name]; return v, ok }
	cfg, err := parseSettings([]string{"-m", "fixture.gguf"}, io.Discard, lookup)
	if err != nil || !cfg.generation.SkipChatParsing || !cfg.unifiedKV {
		t.Fatalf("environment alone: skip=%v unified=%v err=%v", cfg.generation.SkipChatParsing, cfg.unifiedKV, err)
	}
	cfg, err = parseSettings([]string{"-m", "fixture.gguf", "--no-skip-chat-parsing", "--no-kvu"}, io.Discard, lookup)
	if err != nil || cfg.generation.SkipChatParsing || cfg.unifiedKV {
		t.Fatalf("negated flags: skip=%v unified=%v err=%v", cfg.generation.SkipChatParsing, cfg.unifiedKV, err)
	}
}

func TestReasoningPreserveSetting(t *testing.T) {
	for _, c := range []struct {
		args []string
		env  map[string]string
		want bool
	}{
		{nil, nil, true}, // llama-server's default
		{[]string{"--no-reasoning-preserve"}, nil, false},
		{[]string{"--no-reasoning-preserve"}, map[string]string{"LLAMA_ARG_REASONING_PRESERVE": "1"}, false},
		{[]string{"--no-reasoning-preserve", "--reasoning-preserve"}, nil, true},
		{nil, map[string]string{"LLAMA_ARG_REASONING_PRESERVE": "0"}, false},
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture.gguf"}, c.args...), io.Discard, func(name string) (string, bool) {
			v, ok := c.env[name]
			return v, ok
		})
		if err != nil || cfg.generation.PreserveReasoning == nil || *cfg.generation.PreserveReasoning != c.want || len(cfg.compatNotes) != 0 {
			t.Errorf("%v %v: %v, %v, notes %q; want %v", c.args, c.env, cfg.generation.PreserveReasoning, err, cfg.compatNotes, c.want)
		}
	}
}

// --no-host is llama-server's host-buffer switch, so it must not stop
// LLAMA_ARG_HOST from setting the listen address.
func TestNoHostKeepsHostEnvironment(t *testing.T) {
	lookup := func(name string) (string, bool) {
		if name == "LLAMA_ARG_HOST" {
			return "0.0.0.0", true
		}
		return "", false
	}
	cfg, err := parseSettings([]string{"-m", "fixture.gguf", "--no-host"}, io.Discard, lookup)
	if err != nil || cfg.host != "0.0.0.0" {
		t.Fatalf("host %q, %v", cfg.host, err)
	}
}

func TestSpecialSetting(t *testing.T) {
	for args, want := range map[string]bool{"": false, "--special": true, "-sp": true} {
		cfg, err := parseSettings(append([]string{"-m", "fixture.gguf"}, strings.Fields(args)...), io.Discard, noEnvironment)
		if err != nil || cfg.generation.Special != want || len(cfg.compatNotes) != 0 {
			t.Errorf("%q: %v, %v, notes %q", args, cfg.generation.Special, err, cfg.compatNotes)
		}
	}
}

func TestShardSetting(t *testing.T) {
	cfg, err := parseSettings([]string{"-m", "m-00001-of-00003.gguf", "--shard", "/a/m-00002-of-00003.gguf,/b/ple.gguf", "--ple", "/c/x.gguf"}, io.Discard, noEnvironment)
	if err != nil || !slices.Equal(cfg.shards, []string{"/a/m-00002-of-00003.gguf", "/b/ple.gguf", "/c/x.gguf"}) || len(cfg.compatNotes) != 0 {
		t.Fatalf("%q, %v, notes %q", cfg.shards, err, cfg.compatNotes)
	}
	cfg, err = parseSettings([]string{"-m", "m.gguf"}, io.Discard, func(name string) (string, bool) {
		return "/d/y.gguf", name == "LLAMA_ARG_SHARD"
	})
	if err != nil || !slices.Equal(cfg.shards, []string{"/d/y.gguf"}) {
		t.Fatalf("environment: %q, %v", cfg.shards, err)
	}
	if _, err := parseSettings([]string{"-m", "m.gguf", "--shard", "a,,b"}, io.Discard, noEnvironment); err == nil {
		t.Fatal("accepted an empty shard path")
	}
}

func TestUsageSpelling(t *testing.T) {
	var help string
	for _, arg := range []string{"--help", "-h", "--usage"} {
		var out strings.Builder
		_, err := parseSettings([]string{arg}, &out, noEnvironment)
		if err != flag.ErrHelp || !strings.Contains(out.String(), "-model") {
			t.Fatalf("%s: expected model help, got %v", arg, err)
		}
		if help != "" && help != out.String() {
			t.Errorf("%s differs from --help", arg)
		}
		help = out.String()
	}
}

func TestSSEPingInterval(t *testing.T) {
	for _, tc := range []struct {
		env, flag string
		want      time.Duration
		invalid   bool
	}{
		{"", "", 30 * time.Second, false},
		{"12", "", 12 * time.Second, false},
		{"12", "5", 5 * time.Second, false},
		{"12", "-1", 0, false},
		{"", "0", 0, false},
		{"", "2147483648", 0, true},
		{"invalid", "", 0, true},
	} {
		args := []string{"-m", "fixture"}
		if tc.flag != "" {
			args = append(args, "--sse-ping-interval", tc.flag)
		}
		cfg, err := parseSettings(args, io.Discard, func(k string) (string, bool) { return tc.env, k == "LLAMA_ARG_SSE_PING_INTERVAL" && tc.env != "" })
		if (err != nil) != tc.invalid || cfg.ssePingInterval != tc.want {
			t.Fatalf("env %q flag %q: interval %s, error %v, want %s (invalid %t)", tc.env, tc.flag, cfg.ssePingInterval, err, tc.want, tc.invalid)
		}
	}
}

func TestSlotPromptSimilarity(t *testing.T) {
	for _, tc := range []struct {
		args []string
		want float64
	}{
		{nil, .1},
		{[]string{"-sps", "0"}, 0},
		{[]string{"--slot-prompt-similarity", "0.5"}, .5},
		{[]string{"-sps", "0.2", "--slot-prompt-similarity=1"}, 1},
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture"}, tc.args...), io.Discard, noEnvironment)
		if err != nil || cfg.slotSimilarity != tc.want || len(cfg.compatNotes) > 0 || cfg.userSet["slot-prompt-similarity"] != (len(tc.args) > 0) {
			t.Fatalf("args %v: got %g, notes %v, error %v", tc.args, cfg.slotSimilarity, cfg.compatNotes, err)
		}
	}
	for _, v := range []string{"-0.1", "1.1", "NaN", "+Inf", "bad"} {
		if _, err := parseSettings([]string{"-m", "fixture", "-sps", v}, io.Discard, noEnvironment); err == nil {
			t.Errorf("accepted %q", v)
		}
	}
}

func TestCommandName(t *testing.T) {
	var help strings.Builder
	_, err := parseSettings([]string{"--help"}, &help, noEnvironment)
	if err != flag.ErrHelp || !strings.HasPrefix(help.String(), "Usage of gollama:") {
		t.Fatalf("unexpected help header: %q, %v", strings.SplitN(help.String(), "\n", 2)[0], err)
	}
	if name, _, _ := strings.Cut(buildVersion(), " "); name != "gollama" {
		t.Fatalf("version reported command %q", name)
	}
}
