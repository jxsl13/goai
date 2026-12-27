package main

import (
	"bytes"
	"io"
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
)

func TestDeepSeekV4AutomaticExpertFallback(t *testing.T) {
	var buf bytes.Buffer
	if err := testutil.EncodeDeepSeekV4GGUF(&buf, true); err != nil {
		t.Fatal(err)
	}
	file, err := gguf.ReadRaw(&buf)
	if err != nil {
		t.Fatal(err)
	}
	raw := &gguf.RawFileHandle{RawFile: file}
	for _, mode := range []string{"auto", "0"} {
		cfg, err := parseSettings([]string{"-m", "fixture.gguf", "-ngl", mode, "-np", "1", "--no-mmproj"}, io.Discard, noEnvironment)
		if err != nil {
			t.Fatal(err)
		}
		var log bytes.Buffer
		cfg.log = &serverLog{config: cfg.logging, out: &log}
		model, release, _, err := loadServeModel(t.Context(), raw, "fixture.gguf", cfg)
		if err != nil {
			t.Fatal(err)
		}
		release(false)
		if model.Engine == nil || strings.Contains(log.String(), "0 routed expert layers on Metal") != (mode == "auto") {
			t.Fatalf("%s: %s", mode, log.String())
		}
	}
}
