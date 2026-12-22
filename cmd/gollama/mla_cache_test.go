package main

import (
	"io"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
)

func TestMLACacheSettings(t *testing.T) {
	parse := func(args ...string) (settings, error) {
		return parseSettings(args, io.Discard, func(string) (string, bool) { return "", false })
	}
	raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Metadata: map[string]any{"general.architecture": "deepseek2"}}}
	compact, err := parse("--mla-cache", "compact")
	if err != nil {
		t.Fatal(err)
	}
	if err := compact.loadBatchOptions(raw); err != nil {
		t.Fatal(err)
	}
	reconstructed, err := parse("--mla-cache", "reconstructed")
	if err != nil {
		t.Fatal(err)
	}
	if err := reconstructed.loadBatchOptions(raw); err != nil {
		t.Fatal(err)
	}
	if len(compact.batchOptions) != 0 || len(reconstructed.batchOptions) != 1 || compact.batchLayout == reconstructed.batchLayout {
		t.Fatal("cache layouts share a calibration key or decoder options")
	}
	for _, extra := range [][]string{{"--kv-type", "q8"}, {"--kv-unified"}, {"--cache-disk", "dir"}, {"--device", "none"}, {"--embedding"}} {
		args := append([]string{"--mla-cache", "reconstructed"}, extra...)
		if _, err := parse(args...); err == nil {
			t.Errorf("accepted %v", args)
		}
	}
	if _, err := parse("--mla-cache", "missing"); err == nil {
		t.Fatal("accepted unknown MLA cache layout")
	}
}
