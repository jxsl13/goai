package main

import (
	"bufio"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/nlp/serve"
)

// samplerFrom applies the server's default sampler options to a fresh sampler.
func samplerFrom(cfg settings) *nlp.Sampler {
	s := &nlp.Sampler{}
	for _, o := range cfg.generation.SamplerOptions {
		o(s)
	}
	return s
}

// llamaServerOption is one option line of llama-server --help.
type llamaServerOption struct {
	names []string
	value bool
}

var helpName = regexp.MustCompile(`^-{1,2}[A-Za-z0-9][\w.-]*`)

// readLlamaServerHelp parses testdata/llama-server-b13435-help.txt, the
// output of `llama-server --help` from llama.cpp b13435. An option line starts
// with "-"; its spellings are separated by commas, and a placeholder after a
// single space (not two, which start the description) means the option takes
// a value.
func readLlamaServerHelp(t *testing.T) []llamaServerOption {
	t.Helper()
	f, err := os.Open("testdata/llama-server-b13435-help.txt")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var opts []llamaServerOption
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "-") || strings.HasPrefix(line, "-----") {
			continue
		}
		var opt llamaServerOption
		for rest := line; ; {
			m := helpName.FindString(rest)
			if m == "" {
				break
			}
			opt.names = append(opt.names, strings.TrimLeft(m, "-"))
			rest = rest[len(m):]
			if strings.HasPrefix(rest, ",") {
				rest = strings.TrimLeft(rest[1:], " ")
				continue
			}
			opt.value = len(rest) > 1 && rest[0] == ' ' && rest[1] != ' '
			break
		}
		opts = append(opts, opt)
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	if len(opts) < 260 {
		t.Fatalf("parsed only %d llama-server options", len(opts))
	}
	return opts
}

// TestLlamaServerFlagsClassified passes every spelling of every llama-server
// option to gollama and checks that it is defined with llama-server's arity:
// a value option consumes its argument and a switch needs none.
func TestLlamaServerFlagsClassified(t *testing.T) {
	opts := readLlamaServerHelp(t)
	// The Homebrew b10566 help also lists these deprecated options.
	opts = append(opts,
		llamaServerOption{names: []string{"mmap", "no-mmap"}},
		llamaServerOption{names: []string{"mlock"}},
		llamaServerOption{names: []string{"dio", "direct-io", "ndio", "no-direct-io"}},
		llamaServerOption{names: []string{"dt", "defrag-thold"}, value: true},
	)
	known := map[string]bool{}
	for _, opt := range opts {
		for _, name := range opt.names {
			known[name] = true
			if name == "h" || name == "help" {
				continue // the flag package prints usage
			}
			args := []string{"-m", "fixture.gguf", "--" + name}
			if opt.value {
				args = append(args, "1")
			}
			_, err := parseSettings(args, io.Discard, noEnvironment)
			if err == nil {
				continue
			}
			for _, bad := range []string{"provided but not defined", "unexpected argument", "needs an argument", "invalid boolean"} {
				if strings.Contains(err.Error(), bad) {
					t.Errorf("--%s (value %v): %v", name, opt.value, err)
				}
			}
		}
	}
	for _, c := range llamaServerCompat {
		for _, name := range c.names {
			if !known[name] {
				t.Errorf("llamaServerCompat lists --%s, absent from both llama-server option lists", name)
			}
		}
		if c.reason == "" || (c.action == compatDefault) != (len(c.accept) > 0) {
			t.Errorf("--%s: incomplete entry %+v", c.names[0], c)
		}
	}
}

func TestLlamaServerCompatActions(t *testing.T) {
	parse := func(args ...string) (settings, error) {
		return parseSettings(append([]string{"-m", "fixture.gguf"}, args...), io.Discard, noEnvironment)
	}
	cfg, err := parse("-fa", "on", "--threads-batch", "8", "-fa", "off", "--no-warmup", "--log-colors", "off", "--no-chat-input-special")
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"--fa has no effect", "--threads-batch has no effect", "--log-colors has no effect", "--no-chat-input-special has no effect"}
	if cfg.warmup {
		t.Fatal("--no-warmup ignored")
	}
	if len(cfg.compatNotes) != len(want) {
		t.Fatalf("notes %q, want one per option", cfg.compatNotes)
	}
	for i, w := range want {
		if !strings.Contains(cfg.compatNotes[i], w) {
			t.Errorf("note %d = %q, want %q", i, cfg.compatNotes[i], w)
		}
	}
	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{"--control-vector", "a.gguf", "-ngl", "0"}, "control vectors need Metal generation"},
		{[]string{"--mirostat", "3"}, "--mirostat must be 0, 1 or 2"},
		{[]string{"--keep", "-2"}, "--keep must be at least -1"},
		{[]string{"--context-shift", "-ngl", "0"}, "--context-shift needs Metal generation"},
		{[]string{"--service-sock", "service.sock"}, "router service sockets"},
		{[]string{"--chat-input-special"}, "server prompt boundary"},
		{[]string{"--repeat-last-n", "-1"}, "--repeat-last-n must be between"},
		{[]string{"--spec-type", "draft-eagle3"}, "--spec-type draft-eagle3 is not supported"},
		{[]string{"-ctk", "q8_0", "-ctv", "f16"}, "must match"},
		{[]string{"-ctk", "q4_0"}, "q4_0 is not supported"},
		{[]string{"--spec-type", "none", "--speculative", "mtp"}, "conflicts"},
		{[]string{"--typical", "2"}, "--typical must be in [0,1]"},
	} {
		if _, err := parse(c.args...); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%v: error %v, want %q", c.args, err, c.want)
		}
	}
	for _, args := range [][]string{{"--keep", "0"}, {"--context-shift", "-k", "-1"}, {"--no-context-shift"}} {
		if cfg, err := parse(args...); err != nil || len(cfg.compatNotes) != 0 {
			t.Errorf("%v: %v, notes %q", args, err, cfg.compatNotes)
		}
	}
	if cfg, err := parse("--context-shift", "--keep", "5"); err != nil || !cfg.contextShift || cfg.generation.Keep != 5 {
		t.Errorf("--context-shift --keep 5: %v %d %v", cfg.contextShift, cfg.generation.Keep, err)
	}
	if cfg, err := parse("--context-shift", "--no-context-shift"); err != nil || cfg.contextShift {
		t.Errorf("--no-context-shift: %v %v", cfg.contextShift, err)
	}
}

func TestLlamaServerSpeculativeAndKVTypes(t *testing.T) {
	for _, c := range []struct {
		args []string
		spec gpu.SpeculativeMode
		q8   bool
	}{
		{[]string{"--spec-type", "none"}, gpu.SpeculativeOff, false},
		{[]string{"--spec-type", "draft-mtp"}, gpu.SpeculativeMTP, false},
		{[]string{"--spec-type", "ngram-simple,ngram-map-k"}, gpu.SpeculativePromptLookup, false},
		{[]string{"-ctk", "q8_0", "-ctv", "q8_0"}, gpu.SpeculativeAuto, true},
		{[]string{"--cache-type-v", "q8_0"}, gpu.SpeculativeAuto, true},
		{[]string{"-ctk", "f16", "--kv-type", "f16"}, gpu.SpeculativeAuto, false},
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture.gguf"}, c.args...), io.Discard, noEnvironment)
		if err != nil {
			t.Fatalf("%v: %v", c.args, err)
		}
		if cfg.speculative != c.spec || cfg.planning.q8KV != c.q8 {
			t.Errorf("%v: speculative %s q8 %v, want %s %v", c.args, cfg.speculative, cfg.planning.q8KV, c.spec, c.q8)
		}
		if c.spec != gpu.SpeculativeAuto && !cfg.userSet["speculative"] {
			t.Errorf("%v: the mapped speculation setting must be explicit in the plan", c.args)
		}
		if c.q8 {
			memory := plannerFixture(t)
			plan, err := MakePlan(planningHost(16), memory, nil, cfg)
			if err != nil || plan.PoolTokens == 0 || plan.PoolBytes != plan.PoolTokens*memory.KVBytes(true) {
				t.Errorf("%v: the mapped Q8 option must plan a pool of Q8 pages: %+v, %v", c.args, plan, err)
			}
		}
	}
}

// TestLlamaServerSamplingDefaults checks that the llama-server sampling flags
// reach the default sampler: each changes its field, and the defaults leave
// the added samplers disabled.
func TestLlamaServerSamplingDefaults(t *testing.T) {
	cfg, err := parseSettings([]string{"-m", "fixture.gguf", "--typical-p", "0.9", "--top-nsigma", "1.5",
		"--xtc-probability", "0.5", "--xtc-threshold", "0.2", "--repeat-last-n", "0"}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	s := samplerFrom(cfg)
	if s.Typical != 0.9 || s.TopNSigma != 1.5 || s.XTCProbability != 0.5 || s.XTCThreshold != 0.2 || cfg.generation.RepeatLastN == nil || *cfg.generation.RepeatLastN != 0 {
		t.Errorf("sampler %+v", s)
	}
	cfg, err = parseSettings([]string{"-m", "fixture.gguf"}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	s = samplerFrom(cfg)
	if s.Typical != 1 || s.TopNSigma > 0 || s.XTCProbability != 0 || cfg.generation.RepeatLastN == nil || *cfg.generation.RepeatLastN != 64 {
		t.Errorf("default sampler %+v", s)
	}
	if len(cfg.compatNotes) != 0 {
		t.Errorf("default run printed notes %q", cfg.compatNotes)
	}
}

// TestLlamaServerGenerationExtras checks the DRY, logit-bias and grammar
// defaults, including llama-server's "0 disables DRY" window.
func TestLlamaServerGenerationExtras(t *testing.T) {
	dir := t.TempDir()
	schemaFile := dir + "/schema.json"
	if err := os.WriteFile(schemaFile, []byte(`{"type":"object","properties":{"a":{"type":"integer"}}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	parse := func(args ...string) (settings, error) {
		return parseSettings(append([]string{"-m", "fixture.gguf"}, args...), io.Discard, noEnvironment)
	}
	cfg, err := parse("--dry-multiplier", "0.8", "--dry-base", "2", "--dry-allowed-length", "3", "--dry-penalty-last-n", "-1",
		"-l", "15+1.5", "--logit-bias", "2-inf", "-l", "15-2", "-jf", schemaFile)
	if err != nil {
		t.Fatal(err)
	}
	s := samplerFrom(cfg)
	if s.DRYMultiplier != 0.8 || s.DRYBase != 2 || s.DRYAllowedLen != 3 || *cfg.generation.DRYLastN != -1 {
		t.Errorf("DRY sampler %+v", s)
	}
	if !slices.Equal(cfg.generation.DRYBreakers, defaultDRYBreakers) {
		t.Errorf("breakers %q", cfg.generation.DRYBreakers)
	}
	if len(cfg.generation.LogitBias) != 2 || cfg.generation.LogitBias[15] != -2 || !math.IsInf(float64(cfg.generation.LogitBias[2]), -1) {
		t.Errorf("logit bias %v", cfg.generation.LogitBias)
	}
	if !strings.Contains(cfg.generation.Grammar, "root ::=") {
		t.Errorf("schema grammar %q", cfg.generation.Grammar)
	}

	cfg, err = parse("--dry-multiplier", "0.8", "--dry-penalty-last-n", "0", "--dry-sequence-breaker", `\n`)
	if err != nil || *cfg.generation.DRYLastN != 0 {
		t.Errorf("window 0 must disable DRY: %v %+v", err, cfg.generation)
	}
	cfg, err = parse("--dry-multiplier", "0.8", "--dry-penalty-last-n", "128", "--dry-sequence-breaker", `\n`, "--dry-sequence-breaker", "###")
	if err != nil || *cfg.generation.DRYLastN != 128 || !slices.Equal(cfg.generation.DRYBreakers, []string{"\n", "###"}) {
		t.Errorf("breakers: %v %q", err, cfg.generation.DRYBreakers)
	}
	cfg, err = parse("--dry-multiplier", "0.8", "--dry-sequence-breaker", "none")
	if err != nil || len(cfg.generation.DRYBreakers) != 0 || samplerFrom(cfg).DRYMultiplier != 0.8 {
		t.Errorf("none: %v %q", err, cfg.generation.DRYBreakers)
	}
	cfg, err = parse("--grammar", `root ::= "yes" | "no"`)
	if err != nil || cfg.generation.Grammar != `root ::= "yes" | "no"` {
		t.Errorf("grammar: %v %q", err, cfg.generation.Grammar)
	}
	cfg, err = parse()
	if err != nil || cfg.generation.Grammar != "" || cfg.generation.LogitBias != nil || !slices.Equal(cfg.generation.DRYBreakers, defaultDRYBreakers) || *cfg.generation.DRYLastN != 64 || samplerFrom(cfg).DRYMultiplier != 0 {
		t.Errorf("defaults: %v %+v", err, cfg.generation)
	}
	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{"-l", "15"}, "TOKEN_ID+BIAS"},
		{[]string{"-l", "x+1"}, "invalid token id"},
		{[]string{"-l", "1+101"}, "[-100, 100]"},
		{[]string{"-l", "1+inf"}, "[-100, 100]"},
		{[]string{"-l", "1+nan"}, "invalid bias"},
		{[]string{"--dry-base", "0.5"}, "--dry-base"},
		{[]string{"--dry-allowed-length", "0"}, "--dry-allowed-length"},
		{[]string{"--dry-multiplier", "0.8", "--dry-sequence-breaker", "none", "--dry-sequence-breaker", "x"}, "none cannot"},
		{[]string{"--grammar", "root ::= yes"}, "never defined"},
		{[]string{"--grammar", `root ::= "a"`, "-j", `{}`}, "only one of"},
		{[]string{"-j", `{"type":"bogus"}`}, "--json-schema"},
		{[]string{"--grammar-file", dir + "/missing"}, "--grammar-file"},
	} {
		if _, err := parse(c.args...); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%v: error %v, want %q", c.args, err, c.want)
		}
	}
}

// TestLlamaServerLoRAFlags checks --lora, --lora-scaled and
// --lora-init-without-apply against llama-server's spellings and semantics.
func TestLlamaServerLoRAFlags(t *testing.T) {
	cfg, err := parseSettings([]string{"-m", "fixture.gguf", "--lora", "a.gguf,b.gguf",
		"--lora-scaled", "C:/x.gguf:0.5,d.gguf:-1", "--lora", "e.gguf"}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	want := []serve.LoRAAdapter{{Path: "a.gguf", Scale: 1}, {Path: "b.gguf", Scale: 1},
		{Path: "C:/x.gguf", Scale: 0.5}, {Path: "d.gguf", Scale: -1}, {Path: "e.gguf", Scale: 1}}
	if !slices.Equal(cfg.lora, want) {
		t.Errorf("adapters %v, want %v", cfg.lora, want)
	}
	cfg, err = parseSettings([]string{"-m", "fixture.gguf", "--lora-scaled", "a.gguf:2", "--lora-init-without-apply"}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(cfg.lora, []serve.LoRAAdapter{{Path: "a.gguf"}}) {
		t.Errorf("--lora-init-without-apply adapters %v", cfg.lora)
	}
	for _, bad := range [][]string{
		{"--lora-scaled", "a.gguf"}, {"--lora-scaled", "a.gguf:x"}, {"--lora-scaled", "a.gguf:NaN"}, {"--lora", "a.gguf,"},
		{"--lora", "a.gguf", "--embedding"}, {"--lora", "a.gguf", "--device", "none"},
	} {
		if _, err := parseSettings(append([]string{"-m", "fixture.gguf"}, bad...), io.Discard, noEnvironment); err == nil {
			t.Errorf("%v accepted", bad)
		}
	}
}

func TestLlamaServerCORSFlags(t *testing.T) {
	parse := func(env map[string]string, args ...string) (settings, error) {
		lookup := func(name string) (string, bool) { v, ok := env[name]; return v, ok }
		return parseSettings(append([]string{"-m", "fixture.gguf"}, args...), io.Discard, lookup)
	}
	cfg, err := parse(nil)
	if err != nil || cfg.cors != nil {
		t.Fatalf("default CORS %+v, %v; want none", cfg.cors, err)
	}
	cfg, err = parse(nil, "--cors-origins", "https://a.example, http://b.test:3000", "--no-cors-credentials", "--cors-methods", "GET, POST")
	if err != nil {
		t.Fatal(err)
	}
	if c := cfg.cors; c == nil || !slices.Equal(c.Origins, []string{"https://a.example", "http://b.test:3000"}) ||
		c.Credentials || c.Methods != "GET, POST" || c.Headers != "*" {
		t.Fatalf("CORS %+v", cfg.cors)
	}
	cfg, err = parse(map[string]string{"LLAMA_ARG_CORS_ORIGINS": "*", "LLAMA_ARG_CORS_CREDENTIALS": "false"})
	if err != nil || cfg.cors == nil || !slices.Equal(cfg.cors.Origins, []string{"*"}) || cfg.cors.Credentials {
		t.Fatalf("CORS from env %+v, %v", cfg.cors, err)
	}
	for _, args := range [][]string{{"--cors-methods", "GET"}, {"--no-cors-credentials"}, {"--cors-origins", "*,https://a.example"}} {
		if _, err := parse(nil, args...); err == nil {
			t.Errorf("%v was accepted", args)
		}
	}

	// CORS runs before the API key check: a preflight needs no key, and a
	// rejected origin never reaches it.
	cfg, err = parse(nil, "--cors-origins", "https://a.example", "--api-key", "secret")
	if err != nil {
		t.Fatal(err)
	}
	h := cfg.wrapHandler(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusNoContent) }))
	for _, tc := range []struct {
		method, origin, auth string
		status               int
	}{
		{http.MethodOptions, "https://a.example", "", http.StatusOK},
		{http.MethodPost, "https://a.example", "", http.StatusUnauthorized},
		{http.MethodPost, "https://a.example", "Bearer secret", http.StatusNoContent},
		{http.MethodPost, "https://evil.example", "Bearer secret", http.StatusForbidden},
	} {
		r := httptest.NewRequest(tc.method, "/v1/models", nil)
		r.Header.Set("Origin", tc.origin)
		if tc.auth != "" {
			r.Header.Set("Authorization", tc.auth)
		}
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		if w.Code != tc.status {
			t.Errorf("%s from %s: status %d, want %d", tc.method, tc.origin, w.Code, tc.status)
		}
	}
}

func TestLlamaServerChatTemplateKwargs(t *testing.T) {
	parse := func(env map[string]string, args ...string) (settings, error) {
		lookup := func(name string) (string, bool) { v, ok := env[name]; return v, ok }
		return parseSettings(append([]string{"-m", "fixture.gguf"}, args...), io.Discard, lookup)
	}
	for _, tc := range []struct {
		env  map[string]string
		args []string
		want *bool
	}{
		{nil, []string{"--chat-template-kwargs", `{"enable_thinking":false}`}, new(false)},
		{nil, []string{"--chat-template-kwargs", `{"enable_thinking":true}`, "--reasoning", "on"}, new(true)},
		{nil, []string{"--chat-template-kwargs", `{}`}, nil},
		{map[string]string{"LLAMA_ARG_CHAT_TEMPLATE_KWARGS": `{"enable_thinking":false}`}, nil, new(false)},
	} {
		cfg, err := parse(tc.env, tc.args...)
		if err != nil {
			t.Fatalf("%v %v: %v", tc.env, tc.args, err)
		}
		got := cfg.generation.EnableThinking
		if (got == nil) != (tc.want == nil) || got != nil && *got != *tc.want {
			t.Fatalf("%v %v: enable_thinking %v, want %v", tc.env, tc.args, got, tc.want)
		}
	}
	for _, args := range [][]string{
		{"--chat-template-kwargs", `{"enable_thinking":"no"}`},
		{"--chat-template-kwargs", `{"enable_thinking":null}`},
		{"--chat-template-kwargs", `{"custom":1}`},
		{"--chat-template-kwargs", `{"enable_thinking":true,"custom":true}`},
		{"--chat-template-kwargs", `[true]`},
		{"--chat-template-kwargs", `null`},
		{"--chat-template-kwargs", `{"enable_thinking":true}`, "--reasoning", "off"},
	} {
		if _, err := parse(nil, args...); err == nil {
			t.Errorf("%v was accepted", args)
		}
	}
}

// TestSamplerOrderFlags checks the order that each spelling selects. As in
// llama-server, the last flag wins and adaptive-p needs a chain that lists it.
func TestSamplerOrderFlags(t *testing.T) {
	const adaptive = "only affects requests that list adaptive_p"
	for _, tc := range []struct {
		args  []string
		want  []nlp.SamplerStage // nil: the default
		notes int
	}{
		{nil, nil, 0},
		{[]string{"--samplers", "top_k;min-p;Temp"}, []nlp.SamplerStage{nlp.StageTopK, nlp.StageMinP, nlp.StageTemperature}, 0},
		{[]string{"--samplers", "top_k;infill"}, []nlp.SamplerStage{nlp.StageTopK, nlp.StageInfill}, 0},
		{[]string{"--samplers", ""}, []nlp.SamplerStage{}, 0},
		{[]string{"--sampling-seq", "pk"}, []nlp.SamplerStage{nlp.StageTopP, nlp.StageTopK}, 0},
		{[]string{"--samplers", "xtc", "--sampler-seq", "edskypmxt"}, nlp.DefaultSamplerStages(), 0},
		{[]string{"--sampler-seq", "k", "--samplers", "xtc"}, []nlp.SamplerStage{nlp.StageXTC}, 0},
		{[]string{"--samplers", "min_p;adaptive_p", "--adaptive-target", "0.3", "--adaptive-decay", "0.5"}, []nlp.SamplerStage{nlp.StageMinP, nlp.StageAdaptiveP}, 0},
		{[]string{"--adaptive-target", "0.3", "--adaptive-decay", "0.5"}, nil, 2},
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture.gguf"}, tc.args...), io.Discard, noEnvironment)
		if err != nil {
			t.Fatalf("%q: %v", tc.args, err)
		}
		got := cfg.generation.Samplers
		if !slices.Equal(got, tc.want) || (got == nil) != (tc.want == nil) {
			t.Errorf("%q: order %q, want %q", tc.args, got, tc.want)
		}
		if len(cfg.compatNotes) != tc.notes || tc.notes > 0 && !strings.Contains(cfg.compatNotes[0], adaptive) {
			t.Errorf("%q: notes %q, want %d", tc.args, cfg.compatNotes, tc.notes)
		}
		target, decay := -1.0, 0.9
		if slices.Contains(tc.args, "--adaptive-target") {
			target, decay = 0.3, 0.5
		}
		if *cfg.generation.AdaptiveTarget != target || *cfg.generation.AdaptiveDecay != decay {
			t.Errorf("%q: adaptive-p %v, %v", tc.args, *cfg.generation.AdaptiveTarget, *cfg.generation.AdaptiveDecay)
		}
	}
	for _, args := range [][]string{{"--samplers", "top_k;top_q"}, {"--sampler-seq", "kq"}, {"--adaptive-target", "1.1"}, {"--adaptive-decay", "1"}, {"--adaptive-decay", "-0.1"}} {
		if _, err := parseSettings(append([]string{"-m", "fixture.gguf"}, args...), io.Discard, noEnvironment); err == nil {
			t.Errorf("%q was accepted", args)
		}
	}
}

// TestOptionsThatMatchGollama checks that options which ask for what gollama
// already does are accepted.
func TestOptionsThatMatchGollama(t *testing.T) {
	for _, tc := range []struct {
		args  []string
		notes int
		err   string
	}{
		{[]string{"--moe-cache-fit"}, 1, ""},
		{[]string{"--moe-cache-cpu-share", "0"}, 0, ""},
		{[]string{"--moe-cache-cpu-share", "0.5"}, 0, whyExpertCache},
		{[]string{"--no-agent"}, 1, ""},
		{[]string{"--agent"}, 0, whyTools},
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture.gguf"}, tc.args...), io.Discard, noEnvironment)
		if tc.err == "" && (err != nil || len(cfg.compatNotes) != tc.notes) || tc.err != "" && (err == nil || !strings.Contains(err.Error(), tc.err)) {
			t.Errorf("%q: notes %q, error %v", tc.args, cfg.compatNotes, err)
		}
	}
}

func TestCacheList(t *testing.T) {
	cache := t.TempDir()
	path := filepath.Join(cache, "hf", "unsloth", "Qwen3-4B-GGUF", "rev", "Qwen3-4B-Q4_K_M.gguf")
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	for _, flag := range []string{"--cache-list", "-cl"} {
		env := map[string]string{"LLAMA_CACHE": cache}
		cfg, err := parseSettings([]string{flag}, io.Discard, func(name string) (string, bool) { v, ok := env[name]; return v, ok })
		if err != nil {
			t.Fatalf("%s without a model: %v", flag, err)
		}
		if !cfg.cacheList || cfg.modelSource.Cache != cache {
			t.Fatalf("%s: cacheList %v, cache %q", flag, cfg.cacheList, cfg.modelSource.Cache)
		}
		var out strings.Builder
		if err := listCachedModels(&out, cfg.modelSource.Cache); err != nil {
			t.Fatal(err)
		}
		if want := "number of models in cache: 1\n   1. unsloth/Qwen3-4B-GGUF:Q4_K_M\n"; out.String() != want {
			t.Fatalf("%s printed %q, want %q", flag, out.String(), want)
		}
	}
}

func TestNamedLoRAFlags(t *testing.T) {
	cfg, err := parseSettings([]string{"-m", "fixture.gguf", "--lora-modules", "one=a.gguf", "--lora-modules", "two=b=c.gguf"}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	want := []serve.LoRAAdapter{{Name: "one", Path: "a.gguf"}, {Name: "two", Path: "b=c.gguf"}}
	if !slices.Equal(cfg.lora, want) {
		t.Fatalf("got %v, want %v", cfg.lora, want)
	}
	for _, bad := range []string{"one", "=a", "one=", " =a"} {
		if _, err := parseSettings([]string{"-m", "fixture.gguf", "--lora-modules", bad}, io.Discard, noEnvironment); err == nil {
			t.Errorf("accepted %q", bad)
		}
	}
}

func TestWarmupFlags(t *testing.T) {
	for _, tc := range []struct {
		args []string
		want bool
	}{
		{nil, true}, {[]string{"--no-warmup"}, false}, {[]string{"--no-warmup=false"}, true},
		{[]string{"--warmup=false"}, false}, {[]string{"--no-warmup", "--warmup"}, true},
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture.gguf"}, tc.args...), io.Discard, noEnvironment)
		if err != nil || cfg.warmup != tc.want || cfg.userSet["warmup"] != (len(tc.args) > 0) || cfg.userSet["no-warmup"] {
			t.Errorf("%v: warmup=%t provided=%v err=%v", tc.args, cfg.warmup, cfg.userSet, err)
		}
	}
}

func TestFixedNgramOptions(t *testing.T) {
	parse := func(args ...string) (settings, error) {
		return parseSettings(append([]string{"-m", "fixture.gguf"}, args...), io.Discard, noEnvironment)
	}
	for _, tc := range []struct {
		args []string
		want gpu.NgramLookup
	}{
		{[]string{"--spec-type", "ngram-simple"}, gpu.NgramLookup{Size: 12, Draft: 48, MinHits: 1}},
		{[]string{"--spec-type=ngram-simple", "--spec-ngram-simple-size-n", "4", "--spec-ngram-simple-size-m", "8", "--spec-ngram-simple-min-hits", "2"}, gpu.NgramLookup{Size: 4, Draft: 8, MinHits: 2}},
		{[]string{"--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "1", "--spec-ngram-simple-size-m", "1024"}, gpu.NgramLookup{Size: 1, Draft: 1024, MinHits: 1}},
		{[]string{"--spec-type", "ngram-map-k"}, gpu.NgramLookup{Size: 12, Draft: 48, MinHits: 1, Mode: gpu.NgramMapK}},
		{[]string{"--spec-type=ngram-map-k", "--spec-ngram-map-k-size-n", "7", "--spec-ngram-map-k-size-m", "3", "--spec-ngram-map-k-min-hits", "2"}, gpu.NgramLookup{Size: 7, Draft: 3, MinHits: 2, Mode: gpu.NgramMapK}},
		{[]string{"--spec-type", "ngram-map-k4v"}, gpu.NgramLookup{Size: 12, Draft: 48, MinHits: 1, Mode: gpu.NgramMapK4V}},
		{[]string{"--spec-type=ngram-map-k4v", "--spec-ngram-map-k4v-size-n", "7", "--spec-ngram-map-k4v-size-m", "3", "--spec-ngram-map-k4v-min-hits", "2"}, gpu.NgramLookup{Size: 7, Draft: 3, MinHits: 2, Mode: gpu.NgramMapK4V}},
		{[]string{"--spec-type", "ngram-map-k4v,ngram-map-k"}, gpu.NgramLookup{Size: 12, Draft: 48, MinHits: 1, Mode: gpu.NgramMapK}},
		{[]string{"--spec-type", "ngram-map-k,ngram-simple"}, gpu.NgramLookup{Size: 12, Draft: 48, MinHits: 1}},
		{[]string{"--spec-type", "ngram-mod"}, gpu.NgramLookup{Mode: gpu.NgramMod, Size: 24, MinDraft: 48, Draft: 64}},
		{[]string{"--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "0", "--spec-ngram-mod-n-max", "0", "--spec-ngram-mod-n-match", "1"}, gpu.NgramLookup{Mode: gpu.NgramMod, Size: 1}},
		{[]string{"--spec-default", "--spec-ngram-mod-n-match", "1024", "--spec-ngram-mod-n-min", "1024", "--spec-ngram-mod-n-max", "1024"}, gpu.NgramLookup{Mode: gpu.NgramMod, Size: 1024, MinDraft: 1024, Draft: 1024}},
		{[]string{"--spec-type", "ngram-mod,ngram-map-k"}, gpu.NgramLookup{Mode: gpu.NgramMapK, Size: 12, Draft: 48, MinHits: 1}},
		{[]string{"--speculative", "prompt-lookup"}, gpu.NgramLookup{}},
	} {
		cfg, err := parse(tc.args...)
		if err != nil {
			t.Fatal(err)
		}
		plan := Plan{Speculation: cfg.speculative}
		if got := plannedSchedulerConfig(cfg, plan); got.Ngram != tc.want || got.Speculative != gpu.SpeculativePromptLookup {
			t.Errorf("%v: got %+v, want %+v", tc.args, got.Ngram, tc.want)
		}
	}
	for _, flag := range []string{
		"--spec-ngram-simple-size-n", "--spec-ngram-simple-size-m", "--spec-ngram-simple-min-hits",
		"--spec-ngram-map-k-size-n", "--spec-ngram-map-k-size-m", "--spec-ngram-map-k-min-hits",
		"--spec-ngram-map-k4v-size-n", "--spec-ngram-map-k4v-size-m", "--spec-ngram-map-k4v-min-hits",
	} {
		for _, value := range []string{"-1", "0", "1025"} {
			if value == "1025" && strings.HasSuffix(flag, "hits") {
				continue
			}
			if _, err := parse(flag, value); err == nil || !strings.Contains(err.Error(), flag) {
				t.Errorf("%s %s: %v", flag, value, err)
			}
		}
	}
	for _, flag := range []string{"--spec-ngram-mod-n-match", "--spec-ngram-mod-n-min", "--spec-ngram-mod-n-max"} {
		for _, value := range []string{"-1", "1025", "0"} {
			if value == "0" && !strings.HasSuffix(flag, "match") {
				continue
			}
			if _, err := parse(flag, value); err == nil || !strings.Contains(err.Error(), flag) {
				t.Errorf("%s %s: %v", flag, value, err)
			}
		}
	}
	cfg, err := parse("--spec-ngram-simple-size-n", "4")
	if err != nil || cfg.ngram != (gpu.NgramLookup{}) || !strings.Contains(strings.Join(cfg.compatNotes, " "), "no effect") {
		t.Fatalf("unused options: %v %v", cfg.compatNotes, err)
	}
}

func TestFourBitKVValueOptions(t *testing.T) {
	for _, args := range [][]string{
		{"--kv-type", "q8q4"},
		{"-ctk", "q8_0", "-ctv", "q4_0"},
		{"--cache-type-k", "q8_0", "--cache-type-v", "q4_0", "--kv-type", "q8q4"},
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture.gguf"}, args...), io.Discard, noEnvironment)
		if err != nil {
			t.Fatalf("%v: %v", args, err)
		}
		if !cfg.planning.q8KV || !cfg.planning.q4Values {
			t.Errorf("%v: Q8 %t, four-bit values %t", args, cfg.planning.q8KV, cfg.planning.q4Values)
		}
		memory := plannerFixture(t)
		plan, err := MakePlan(planningHost(16), memory, nil, cfg)
		perToken := memory.RequestKVBytes(gpu.MetalMemoryRequest{Q8: true, Q4Values: true})
		if err != nil || plan.PoolTokens == 0 || plan.PoolBytes != plan.PoolTokens*perToken {
			t.Errorf("%v: %+v, %v", args, plan, err)
		}
		props := startupPlan{Plan: plan, Model: memory, KVType: "q8q4"}.props()
		if props.Plan.KVPerToken != perToken {
			t.Errorf("%v: properties report %d bytes per token, want %d", args, props.Plan.KVPerToken, perToken)
		}
	}
	if cfg, err := parseSettings([]string{"-m", "fixture.gguf", "--kv-type", "q8"}, io.Discard, noEnvironment); err != nil || cfg.planning.q4Values {
		t.Errorf("Q8 selected four-bit values: %t, %v", cfg.planning.q4Values, err)
	}
	// Four-bit keys fail the quality limit, and drafts only offer Q8.
	for _, args := range [][]string{
		{"-ctk", "q4_0", "-ctv", "q4_0"}, {"-ctk", "q4_0", "-ctv", "q8_0"}, {"-ctv", "q4_0"}, {"--kv-type", "q4"},
		{"-ctk", "q8_0", "-ctv", "q4_0", "--kv-type", "q8"},
		{"-md", "draft.gguf", "--spec-type", "draft-simple", "-ctkd", "q8_0", "-ctvd", "q4_0"},
		{"--mla-cache", "reconstructed", "--kv-type", "q8q4"},
	} {
		if _, err := parseSettings(append([]string{"-m", "fixture.gguf"}, args...), io.Discard, noEnvironment); err == nil {
			t.Errorf("%v: accepted", args)
		}
	}
}
