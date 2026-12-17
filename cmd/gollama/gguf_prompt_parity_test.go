package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp/serve"
)

// Set GOAI_TEST_GGUF_PROMPT_MODELS to a JSON file mapping checkpoint IDs in
// the inference correctness matrix to local GGUF paths.
func TestGGUFPromptIDsAgainstLlamaCPP(t *testing.T) {
	pathsFile := os.Getenv("GOAI_TEST_GGUF_PROMPT_MODELS")
	if pathsFile == "" {
		t.Skip("set GOAI_TEST_GGUF_PROMPT_MODELS to compare local checkpoints")
	}
	read := func(path string, dst any) {
		t.Helper()
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(data, dst); err != nil {
			t.Fatal(err)
		}
	}
	var paths map[string]string
	read(pathsFile, &paths)
	if len(paths) == 0 {
		t.Fatal("empty checkpoint map")
	}
	var corpus struct {
		Text        []string `json:"inputs_text"`
		Checkpoints []struct {
			ID     string  `json:"id"`
			Inputs [][]int `json:"inputs"`
		} `json:"checkpoints"`
	}
	read(filepath.Join("..", "..", "internal", "benchcompare", "ggufparity", "testdata", "m2-20261217", "checkpoints.json"), &corpus)
	for _, chk := range corpus.Checkpoints {
		path, ok := paths[chk.ID]
		if !ok {
			continue
		}
		delete(paths, chk.ID)
		t.Run(chk.ID, func(t *testing.T) {
			if len(chk.Inputs) != len(corpus.Text) || len(chk.Inputs) == 0 {
				t.Fatal("invalid reference input count")
			}
			raw, err := gguf.OpenRawModel(path)
			if err != nil {
				t.Fatal(err)
			}
			defer raw.Close()
			cfg, _, err := modelConfig(raw, "")
			if err != nil {
				t.Fatal(err)
			}
			capture := new(fakeSlotEngine)
			cfg.Engine, cfg.Model, cfg.Context = capture, chk.ID, 1024
			server, err := serve.New(cfg)
			if err != nil {
				t.Fatal(err)
			}
			for i, prompt := range corpus.Text {
				payload, err := json.Marshal(map[string]any{"model": chk.ID, "prompt": prompt, "max_tokens": 1, "temperature": 0})
				if err != nil {
					t.Fatal(err)
				}
				w := httptest.NewRecorder()
				server.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/completions", bytes.NewReader(payload)))
				if w.Code != http.StatusOK || len(capture.prompts) != i+1 {
					t.Fatalf("case %d: HTTP %d: %s", i, w.Code, w.Body.String())
				}
				if got := capture.prompts[i]; !slices.Equal(got, chk.Inputs[i]) {
					t.Errorf("case %d: got IDs %v, want %v", i, got, chk.Inputs[i])
				}
			}
		})
	}
	for id := range paths {
		t.Errorf("unknown checkpoint ID %q", id)
	}
}
