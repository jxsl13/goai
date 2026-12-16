package main

import (
	"io"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp/gpu"
)

func TestCacheDiskSettings(t *testing.T) {
	cfg, err := parseSettings([]string{"-m", "fixture.gguf", "-cdisk", "pages", "--cache-disk-max-size", "512"}, io.Discard, func(name string) (string, bool) {
		return "64", name == "LLAMA_ARG_CACHE_DISK_MIN_TOKENS"
	})
	if err != nil {
		t.Fatal(err)
	}
	if cfg.cacheDisk != "pages" || cfg.cacheDiskMaxMiB != 512 || cfg.cacheDiskMinTokens != 64 {
		t.Fatalf("cache disk %q, %d MiB, %d tokens", cfg.cacheDisk, cfg.cacheDiskMaxMiB, cfg.cacheDiskMinTokens)
	}
	defaults, err := parseSettings([]string{"-m", "fixture.gguf"}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	if defaults.cacheDisk != "" || defaults.cacheDiskMaxMiB != -1 || defaults.cacheDiskMinTokens != 1024 {
		t.Fatalf("defaults %q, %d MiB, %d tokens", defaults.cacheDisk, defaults.cacheDiskMaxMiB, defaults.cacheDiskMinTokens)
	}
	for _, args := range [][]string{
		{"--cache-disk-max-size", "0"}, {"--cache-disk-max-size", "-2"},
		{"--cache-disk-max-size", "8796093022208"}, {"--cache-disk-min-tokens", "-1"},
		{"--cache-disk", "pages", "-ngl", "0"}, {"--cache-disk", "pages", "--embedding"},
	} {
		if _, err := parseSettings(append([]string{"-m", "fixture.gguf"}, args...), io.Discard, noEnvironment); err == nil || !strings.Contains(err.Error(), "cache-disk") {
			t.Fatalf("%v accepted: %v", args, err)
		}
	}
}

// Without the paged pool there are no pages to store; say so at startup.
func TestCacheDiskNeedsPagedPool(t *testing.T) {
	cfg := settings{cacheDisk: t.TempDir()}
	_, err := openPlannedDecoder(nil, cfg, Plan{Capacity: 1, MaxContext: 64, Speculation: gpu.SpeculativeOff}, false)
	if err == nil || !strings.Contains(err.Error(), "--cache-disk needs the paged Metal KV pool") {
		t.Fatalf("unpaged plan: %v", err)
	}
}
