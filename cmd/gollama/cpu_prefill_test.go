package main

import (
	"io"
	"testing"
)

// --cpu-prefill reaches the decoder options and gets its own calibration,
// because the measured prompt speed depends on it.
func TestCPUPrefillFlag(t *testing.T) {
	raw := denseFFNFixture(t, 1)
	layout := func(args ...string) (string, int) {
		cfg, err := parseSettings(append([]string{"-m", "fixture"}, args...), io.Discard, noEnvironment)
		if err != nil {
			t.Fatal(err)
		}
		if err := cfg.loadBatchOptions(raw); err != nil {
			t.Fatal(err)
		}
		return cfg.batchLayout, len(cfg.batchOptions)
	}
	plain, none := layout()
	shared, options := layout("--cpu-prefill")
	if none != 0 || options != 1 || plain == shared {
		t.Fatalf("options %d and %d, layouts %q and %q", none, options, plain, shared)
	}
	if _, err := parseSettings([]string{"-m", "fixture", "--cpu-prefill", "-ngl", "0"}, io.Discard, noEnvironment); err == nil {
		t.Fatal("accepted --cpu-prefill without Metal")
	}
}
