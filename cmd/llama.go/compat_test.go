package main

import (
	"bufio"
	"io"
	"os"
	"regexp"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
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

// readLlamaServerHelp parses testdata/llama-server-b13171-help.txt, the
// output of `llama-server --help` from llama.cpp b13171. An option line starts
// with "-"; its spellings are separated by commas, and a placeholder after a
// single space (not two, which start the description) means the option takes
// a value.
func readLlamaServerHelp(t *testing.T) []llamaServerOption {
	t.Helper()
	f, err := os.Open("testdata/llama-server-b13171-help.txt")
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
// option to llama.go and checks that it is defined with llama-server's arity:
// a value option consumes its argument and a switch needs none.
func TestLlamaServerFlagsClassified(t *testing.T) {
	opts := readLlamaServerHelp(t)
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
				t.Errorf("llamaServerCompat lists --%s, which llama-server b13171 does not have", name)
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
	cfg, err := parse("-fa", "on", "--threads-batch", "8", "-fa", "off", "--no-warmup", "--log-colors", "off")
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"--fa has no effect", "--threads-batch has no effect", "--no-warmup has no effect", "--log-colors has no effect"}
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
		{[]string{"--lora", "a.gguf"}, "--lora is not supported: LoRA"},
		{[]string{"--rope-freq-base", "1e6"}, "rotary scaling from the GGUF"},
		{[]string{"--mirostat", "2"}, "--mirostat is not supported"},
		{[]string{"--keep", "16"}, "--keep 16 is not supported (accepted: 0)"},
		{[]string{"--reasoning-budget", "0"}, "thinking budgets"},
		{[]string{"--repeat-last-n", "0"}, "--repeat-penalty 1"},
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
	for _, args := range [][]string{{"--keep", "0"}, {"--reasoning-format", "deepseek"}, {"--reasoning-budget", "-1"}} {
		if cfg, err := parse(args...); err != nil || len(cfg.compatNotes) != 0 {
			t.Errorf("%v: %v, notes %q", args, err, cfg.compatNotes)
		}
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
	}
}

// TestLlamaServerSamplingDefaults checks that the llama-server sampling flags
// reach the default sampler: each changes its field, and the defaults leave
// the added samplers disabled.
func TestLlamaServerSamplingDefaults(t *testing.T) {
	cfg, err := parseSettings([]string{"-m", "fixture.gguf", "--typical-p", "0.9", "--top-nsigma", "1.5",
		"--xtc-probability", "0.5", "--xtc-threshold", "0.2", "--repeat-last-n", "-1"}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	s := samplerFrom(cfg)
	if s.Typical != 0.9 || s.TopNSigma != 1.5 || s.XTCProbability != 0.5 || s.XTCThreshold != 0.2 || s.PenaltyLastN != 0 {
		t.Errorf("sampler %+v", s)
	}
	cfg, err = parseSettings([]string{"-m", "fixture.gguf"}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	s = samplerFrom(cfg)
	if s.Typical != 1 || s.TopNSigma > 0 || s.XTCProbability != 0 || s.PenaltyLastN != 64 {
		t.Errorf("default sampler %+v", s)
	}
	if len(cfg.compatNotes) != 0 {
		t.Errorf("default run printed notes %q", cfg.compatNotes)
	}
}
