package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
)

func TestServerLogFlags(t *testing.T) {
	env := map[string]string{"LLAMA_ARG_LOG_JSONL": "1", "LLAMA_ARG_LOG_FILE": "from-env", "LLAMA_ARG_LOG_VERBOSITY": "1", "LLAMA_ARG_LOG_TIMESTAMPS": "1", "LLAMA_ARG_LOG_PREFIX": "1"}
	parse := func(args ...string) settings {
		t.Helper()
		cfg, err := parseSettings(append([]string{"-m", "fixture.gguf"}, args...), io.Discard, func(k string) (string, bool) { v, ok := env[k]; return v, ok })
		if err != nil {
			t.Fatal(err)
		}
		if len(cfg.compatNotes) > 0 {
			t.Fatal(cfg.compatNotes)
		}
		return cfg
	}
	cfg := parse()
	if !cfg.logging.jsonl || !cfg.logging.prefix || !cfg.logging.timestamps || cfg.logging.path != "from-env" || cfg.logging.verbosity != 1 {
		t.Fatalf("environment %+v", cfg.logging)
	}
	cfg = parse("--no-log-jsonl", "--no-log-timestamps", "--no-log-prefix", "--log-file", "per-server", "-lv", "2")
	if cfg.logging.jsonl || cfg.logging.timestamps || cfg.logging.prefix || cfg.logging.path != "per-server" || cfg.logging.verbosity != 2 {
		t.Fatalf("flags %+v", cfg.logging)
	}
	for _, alias := range []string{"-v", "--verbose", "--log-verbose"} {
		if !parse(alias).logging.verbose {
			t.Fatal(alias)
		}
	}
	if parse("--log-verbosity=5").logging.verbosity != 5 {
		t.Fatal("verbosity alias ignored")
	}
	args := []string{"--log-file", "a", "--log-jsonl", "--log-timestamps", "-lv", "2", "--no-log-prefix", "--log-disable", "-v", "--ctx-size", "128"}
	if got := childArgs(cfg.flags, args); !slices.Equal(got, []string{"--ctx-size", "128"}) {
		t.Fatalf("child args %q", got)
	}
	for k := range env {
		if got := childEnvironment([]string{k + "=x"}); len(got) != 0 {
			t.Fatalf("child environment %q", got)
		}
	}
}

func TestServerLogJSONL(t *testing.T) {
	var stdout, stderr bytes.Buffer
	path := filepath.Join(t.TempDir(), "server.log")
	cfg := logSettings{jsonl: true, verbosity: 3, path: path}
	l, f, err := cfg.open(&stdout, &stderr)
	if err != nil {
		t.Fatal(err)
	}
	fmt.Fprint(l, "hello\nworld\n")
	fmt.Fprintln(atLevel(l, logWarning), "gollama: warning: test")
	l.httpErrors().Print("request failed")
	var wg sync.WaitGroup
	for i := range 16 {
		wg.Go(func() { fmt.Fprintln(l, i) })
	}
	wg.Wait()
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	saved, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if stderr.Len() != 0 || !bytes.Equal(saved, stdout.Bytes()) {
		t.Fatal("file and console differ")
	}
	lines := bytes.Split(bytes.TrimSuffix(saved, []byte("\n")), []byte("\n"))
	if len(lines) != 20 {
		t.Fatalf("got %d lines", len(lines))
	}
	var prev int64
	for i, line := range lines {
		var record struct {
			Type, Level, Msg string
			Time             int64
		}
		if err := json.Unmarshal(line, &record); err != nil {
			t.Fatal(err)
		}
		want := "info"
		if i == 2 {
			want = "warn"
		} else if i == 3 {
			want = "error"
		}
		if record.Type != "log" || record.Level != want || record.Time < prev || !strings.HasSuffix(record.Msg, "\n") {
			t.Fatalf("line %d: %+v", i, record)
		}
		prev = record.Time
	}
}

func TestServerLogPlain(t *testing.T) {
	var stdout, stderr bytes.Buffer
	cfg := logSettings{verbosity: 2, prefix: true}
	l, _, err := cfg.open(&stdout, &stderr)
	if err != nil {
		t.Fatal(err)
	}
	fmt.Fprintln(l, "hidden")
	fmt.Fprintln(atLevel(l, logWarning), "gollama: warning: test")
	l.httpErrors().Print("failed")
	if stdout.Len() != 0 || stderr.String() != "W gollama: warning: test\nE failed\n" {
		t.Fatalf("stdout=%q stderr=%q", stdout.String(), stderr.String())
	}
	cfg.path = t.TempDir()
	if _, _, err := cfg.open(&stdout, &stderr); err == nil {
		t.Fatal("accepted directory as log file")
	}
	cfg.disabled = true
	l, f, err := cfg.open(&stdout, &stderr)
	if err != nil || f != nil {
		t.Fatalf("disabled: %v, %v", f, err)
	}
	stderr.Reset()
	l.httpErrors().Print("silent")
	if stderr.Len() != 0 {
		t.Fatal(stderr.String())
	}
}

func TestServerLogAppendAndTimestamps(t *testing.T) {
	path := filepath.Join(t.TempDir(), "history.log")
	if err := os.WriteFile(path, []byte("previous\n"), 0600); err != nil {
		t.Fatal(err)
	}
	var dst bytes.Buffer
	cfg := logSettings{path: path, timestamps: true, prefix: true, verbosity: 0, verbose: true}
	l, f, err := cfg.open(io.Discard, &dst)
	if err != nil {
		t.Fatal(err)
	}
	fmt.Fprintln(l, "ready")
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(data) != "previous\n"+dst.String() || !strings.HasSuffix(dst.String(), " I ready\n") || strings.Count(dst.String(), ".") != 3 {
		t.Fatalf("file %q console %q", data, dst.String())
	}
}

func BenchmarkServerLog(b *testing.B) {
	p := []byte("plan: 4 slots, 8192 tokens per request\n")
	for _, tc := range []struct {
		name     string
		settings logSettings
	}{
		{"plain", logSettings{verbosity: 3}},
		{"disabled", logSettings{disabled: true}},
		{"jsonl", logSettings{verbosity: 3, jsonl: true}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			logger, _, err := tc.settings.open(io.Discard, io.Discard)
			if err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := logger.Write(p); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
