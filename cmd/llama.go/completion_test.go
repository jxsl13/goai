package main

import (
	"io"
	"os"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// TestBashCompletionSpellings checks every option the completion offers
// against llama-server's help: an option llama-server has must be spelled
// as llama-server spells it, and refused options must not be offered.
func TestBashCompletionSpellings(t *testing.T) {
	help, err := os.ReadFile("testdata/llama-server-b13435-help.txt")
	if err != nil {
		t.Fatal(err)
	}
	spelled := map[string][]string{} // bare name → llama-server spellings
	names := regexp.MustCompile(`^(?:--?[A-Za-z0-9][A-Za-z0-9_-]*,\s*)*--?[A-Za-z0-9][A-Za-z0-9_-]*`)
	option := regexp.MustCompile(`(--?)([A-Za-z0-9][A-Za-z0-9_-]*)`)
	for _, line := range strings.Split(string(help), "\n") {
		for _, m := range option.FindAllStringSubmatch(names.FindString(line), -1) {
			spelled[m[2]] = append(spelled[m[2]], m[1]+m[2])
		}
	}
	if len(spelled) < 300 {
		t.Fatalf("parsed only %d llama-server spellings", len(spelled))
	}
	cfg, err := parseSettings([]string{"--completion-bash"}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	m := regexp.MustCompile(`opts="([^"]*)"`).FindStringSubmatch(cfg.completion)
	if m == nil || !strings.Contains(cfg.completion, "complete -F _llama_go_completions llama.go") {
		t.Fatalf("unexpected script:\n%s", cfg.completion)
	}
	offered := strings.Fields(m[1])
	seen := map[string]bool{}
	for _, opt := range offered {
		name := strings.TrimLeft(opt, "-")
		seen[name] = true
		if want, ok := spelled[name]; ok && !slices.Contains(want, opt) {
			t.Errorf("offers %s, llama-server spells it %s", opt, strings.Join(want, " or "))
		}
	}
	for _, c := range llamaServerCompat {
		for _, name := range c.names {
			if c.action == compatReject && seen[name] {
				t.Errorf("offers refused option %s", name)
			}
		}
	}
	for _, name := range []string{"model", "m", "port", "temp", "cors-origins", "adaptive-target", "cache-list", "cl", "usage"} {
		if !seen[name] {
			t.Errorf("does not offer %s", name)
		}
	}
}
