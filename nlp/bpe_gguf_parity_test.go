package nlp_test

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	osexec "os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

type ggufParityText struct {
	name string
	text string
}

var ggufParityCorpus = []ggufParityText{
	{"english", "It costs 12345 dollars, don't you think? I'M SURE.  Yes!!\n\nNext"},
	{"japanese", "ついに出来た ... この魔法薬なら、誰にも負けないはず! 2:00 AM"},
	{"korean", "조금 있으면 내 생일인데 같이 축하해 줄 친구들이 없네... 50 000Ko"},
	{"chinese", "我的生日就要到了，但我却没有朋友一起庆祝……第3话"},
	{"accents", "Café naïve façade — déjà vu"},
	{"code", "def f(x):\n\treturn x**2  # 100%"},
}

func TestGGUFBPEMatchesLlamaTokenize(t *testing.T) {
	peer := os.Getenv("GOAI_LLAMA_TOKENIZE")
	if peer == "" {
		peer = "llama-tokenize"
	}
	binary, err := osexec.LookPath(peer)
	if err != nil {
		t.Skipf("llama-tokenize is unavailable: %v", err)
	}
	spec := os.Getenv("GOAI_BPE_PARITY_MODELS")
	if spec == "" {
		spec = "../models"
	}
	var files []string
	for _, root := range filepath.SplitList(spec) {
		err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if !d.IsDir() && strings.EqualFold(filepath.Ext(path), ".gguf") {
				files = append(files, path)
			}
			return nil
		})
		if err != nil {
			if os.Getenv("GOAI_BPE_PARITY_MODELS") == "" && errors.Is(err, fs.ErrNotExist) {
				t.Skip("local GGUF fixtures are unavailable")
			}
			t.Fatal(err)
		}
	}
	seen := 0
	verified := make(map[[32]byte]string)
	for _, path := range files {
		raw, err := gguf.OpenRaw(path)
		if err != nil {
			t.Logf("cannot read metadata for %s: %v", path, err)
			continue
		}
		model, _ := raw.Metadata["tokenizer.ggml.model"].(string)
		part, _ := raw.Metadata["split.no"].(uint16)
		pre, _ := raw.Metadata["tokenizer.ggml.pre"].(string)
		if part != 0 || model != "gpt2" && model != "bpe" && model != "gemma4" {
			_ = raw.Close()
			continue
		}
		seen++
		identity, fingerprintable := tokenizerParityIdentity(raw.Metadata)
		checked := false
		name := filepath.Base(path) + "/" + pre
		passed := t.Run(name, func(t *testing.T) {
			if prior, ok := verified[identity]; fingerprintable && ok {
				t.Logf("same vocabulary, rules and architecture as %s", prior)
				return
			}
			first := llamaTokenIDs(t, binary, path, ggufParityCorpus[0].text)
			checked = true
			tokenizer, err := nlp.BPEFromGGUF(raw.Metadata)
			if err != nil {
				t.Fatal(err)
			}
			for i, entry := range ggufParityCorpus {
				t.Run(entry.name, func(t *testing.T) {
					want := first
					if i > 0 {
						want = llamaTokenIDs(t, binary, path, entry.text)
					}
					if got := tokenizer.Encode(entry.text); !slices.Equal(got, want) {
						t.Errorf("GoAI ids %v, llama.cpp ids %v", got, want)
					}
				})
			}
		})
		if checked && passed && fingerprintable {
			verified[identity] = name
		}
		_ = raw.Close()
	}
	if seen == 0 {
		t.Skip("no readable BPE GGUF checkpoints found")
	}
}

func tokenizerParityIdentity(meta map[string]any) ([sha256.Size]byte, bool) {
	tokenizer := map[string]any{"general.architecture": meta["general.architecture"]}
	for key, value := range meta {
		if strings.HasPrefix(key, "tokenizer.ggml.") {
			tokenizer[key] = value
		}
	}
	digest := sha256.New()
	if err := json.NewEncoder(digest).Encode(tokenizer); err != nil {
		return [sha256.Size]byte{}, false
	}
	return [sha256.Size]byte(digest.Sum(nil)), true
}

func llamaTokenIDs(t *testing.T, binary, path, text string) []int {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	cmd := osexec.CommandContext(ctx, binary, "-m", path, "--ids", "--no-bos", "--no-escape", "-p", text)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		message := stderr.String()
		if ctx.Err() != nil {
			t.Fatalf("llama-tokenize timed out for %s: %v", path, ctx.Err())
		}
		if strings.Contains(message, "unknown model architecture") || strings.Contains(message, "failed to load model") ||
			strings.Contains(message, "error loading model") {
			t.Skipf("llama-tokenize cannot load %s: %s", path, strings.TrimSpace(message))
		}
		t.Fatalf("llama-tokenize failed for %s: %v: %s", path, err, message)
	}
	var ids []int
	if err := json.Unmarshal(out, &ids); err != nil {
		t.Fatalf("cannot parse llama-tokenize IDs: %q: %v", out, err)
	}
	return ids
}
