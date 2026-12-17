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

func TestCacheRAMSettings(t *testing.T) {
	for _, tc := range []struct {
		args []string
		env  string
		want int64
	}{
		{nil, "", 8192 << 20},
		{nil, "512", 512 << 20},
		{[]string{"-cram", "64"}, "bad", 64 << 20},
		{[]string{"--cache-ram=0"}, "128", 0},
		{[]string{"--cache-ram=-1"}, "", 0},
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture.gguf"}, tc.args...), io.Discard, func(name string) (string, bool) {
			return tc.env, name == "LLAMA_ARG_CACHE_RAM" && tc.env != ""
		})
		if err != nil {
			t.Fatal(err)
		}
		scheduler := plannedSchedulerConfig(cfg, Plan{PoolBytes: 64 << 20})
		if (scheduler.MaxCheckpoints == -1) != (cfg.cacheRAMMiB == 0) {
			t.Fatalf("cache-ram %d: checkpoint limit %d", cfg.cacheRAMMiB, scheduler.MaxCheckpoints)
		}
		got := scheduler.PromptCacheBytes
		if got != tc.want || len(cfg.compatNotes) > 0 || cfg.userSet["cache-ram"] != (tc.env != "" || len(tc.args) > 0) {
			t.Errorf("args %v env %q: budget %d, notes %v, flags %v", tc.args, tc.env, got, cfg.compatNotes, cfg.userSet)
		}
	}
	for _, args := range [][]string{{"-cram", "-2"}, {"--cache-ram", "2147483648"}, {"-cram", "0", "-cdisk", "pages"}} {
		if _, err := parseSettings(append([]string{"-m", "fixture.gguf"}, args...), io.Discard, noEnvironment); err == nil || !strings.Contains(err.Error(), "cache-ram") {
			t.Errorf("args %v: got %v, want cache-ram error", args, err)
		}
	}
}

func TestCacheIdleSlotsSettings(t *testing.T) {
	for _, tc := range []struct {
		args []string
		env  string
		want bool
	}{
		{nil, "", true},
		{nil, "0", false},
		{[]string{"--no-cache-idle-slots"}, "1", false},
		{[]string{"--no-cache-idle-slots", "--cache-idle-slots"}, "0", true},
		{[]string{"--cache-idle-slots=false"}, "1", false},
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture.gguf"}, tc.args...), io.Discard, func(name string) (string, bool) {
			return tc.env, name == "LLAMA_ARG_CACHE_IDLE_SLOTS" && tc.env != ""
		})
		if err != nil {
			t.Fatal(err)
		}
		got := plannedSchedulerConfig(cfg, Plan{PoolBytes: 64 << 20}).CacheIdleSlots
		if got == nil || *got != tc.want || len(cfg.compatNotes) > 0 {
			t.Fatalf("args %v env %q: cache-idle-slots=%v, notes %v", tc.args, tc.env, cfg.cacheIdleSlots, cfg.compatNotes)
		}
		if plannedSchedulerConfig(cfg, Plan{}).CacheIdleSlots != nil {
			t.Fatal("applied unified cache policy to fixed slots")
		}
	}
}
