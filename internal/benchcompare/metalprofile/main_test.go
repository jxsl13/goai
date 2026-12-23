//go:build darwin && cgo

package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/internal/testutil"
)

func TestRunReplay(t *testing.T) {
	if !metal.RecorderProfilingAvailable() {
		t.Skip("requires Metal timestamp counters")
	}
	dir := t.TempDir()
	o := options{model: testutil.WriteQwen35GGUF(t), tokens: filepath.Join(dir, "tokens.json"), steps: 2, events: 1, tracePath: filepath.Join(dir, "slow.trace"), slow: time.Hour}
	if err := os.WriteFile(o.tokens, []byte("[[3,5,7,9],[7,4,3,5,8]]"), 0600); err != nil {
		t.Fatal(err)
	}
	replayReport := func() report {
		t.Helper()
		var buf bytes.Buffer
		if err := run(o, &buf); err != nil {
			t.Fatal(err)
		}
		var r report
		if err := json.Unmarshal(buf.Bytes(), &r); err != nil {
			t.Fatal(err)
		}
		if len(r.Steps) != 2 || !slices.Equal(r.PromptLengths, []int{2, 3}) || r.Paged != o.paged {
			t.Fatal("incorrect replay dimensions")
		}
		for _, s := range r.Steps {
			if len(s.LogitsSHA256) != 64 || s.ValidationNS <= 0 || s.Profile.OmittedOverflow == 0 || len(s.Profile.Events) != 1 {
				t.Fatalf("invalid sample %+v", s)
			}
		}
		if r.Steps[0].GPUGapNS != 0 || r.Steps[1].GPUGapNS != r.Steps[1].Profile.GPUStart-r.Steps[0].Profile.GPUEnd {
			t.Fatal("incorrect GPU gap")
		}
		return r
	}
	if r := replayReport(); r.TraceFile != "" || r.TraceStep != 0 {
		t.Fatal("unexpected capture")
	}
	if _, err := os.Stat(o.tracePath); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("trace stat: %v", err)
	}
	o.slow = time.Nanosecond
	o.paged = (metal.Backend{}).PagedF16KVAvailable()
	if r := replayReport(); r.TraceFile != o.tracePath || r.TraceStep != 1 {
		t.Fatal("missing capture")
	}
	data, err := os.ReadFile(o.tracePath)
	if err != nil || !bytes.HasPrefix(data, []byte("go 1.")) {
		t.Fatalf("invalid Go trace: %v", err)
	}
	if err := run(o, io.Discard); !errors.Is(err, os.ErrExist) {
		t.Fatalf("existing trace: %v", err)
	}
}

func TestRunInvalidHistories(t *testing.T) {
	o := options{model: "unused", tokens: filepath.Join(t.TempDir(), "tokens.json"), steps: 2, events: 1}
	for _, data := range []string{"[]", "[[1,2]]", "[[1,2,3],[]]", "[1]"} {
		if err := os.WriteFile(o.tokens, []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
		if err := run(o, io.Discard); err == nil || errors.Is(err, os.ErrNotExist) {
			t.Errorf("history %s: %v", data, err)
		}
	}
}
