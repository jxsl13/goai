package serve

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// TestVisionMediaPath reads file:// images below Vision.Media, as
// llama-server's --media-path, and refuses paths that leave it.
func TestVisionMediaPath(t *testing.T) {
	pngBytes := func(w, h int) []byte {
		raw, err := base64.StdEncoding.DecodeString(strings.TrimPrefix(pngDataURL(t, w, h), "data:image/png;base64,"))
		if err != nil {
			t.Fatal(err)
		}
		return raw
	}
	parent := t.TempDir()
	media := filepath.Join(parent, "media")
	for name, data := range map[string][]byte{
		"media/img/a.png": pngBytes(12, 9),
		"media/big.png":   pngBytes(400, 400),
		"outside.png":     pngBytes(5, 5),
	} {
		path := filepath.Join(parent, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, data, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Symlink(filepath.Join(parent, "outside.png"), filepath.Join(media, "link.png")); err != nil {
		t.Fatal(err)
	}
	if len(pngBytes(400, 400)) <= 1000 {
		t.Fatal("big.png does not exceed the test's byte limit")
	}
	root, err := os.OpenRoot(media)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	info, err := root.Stat("img/a.png")
	if err != nil {
		t.Fatal(err)
	}
	for _, limit := range []int64{info.Size(), math.MaxInt64} {
		v := Vision{Media: root.FS(), MaxBytes: limit}
		if _, err := v.decodeImage(t.Context(), "file://img/a.png"); err != nil {
			t.Fatalf("file at limit %d: %v", limit, err)
		}
	}
	tpl, err := nlp.NewChatTemplate("qwen35")
	if err != nil {
		t.Fatal(err)
	}
	var seen ImageRequest
	images := testImageEngine(func(_ context.Context, req ImageRequest) (Stream, error) {
		seen = req
		return &testImageStream{testStream{ids: []int{'o', 'k'}}, 1}, nil
	})
	text := testEngine(func(context.Context, gpu.BatchRequest) (Stream, error) {
		return &testStream{ids: []int{'t'}}, nil
	})
	handler, err := New(Config{Model: "qwen", Context: 4096, Vocabulary: 256, EOS: []int{0}, Tokenizer: bytesTokenizer{},
		Template: tpl, Engine: text, Vision: &Vision{Engine: images, MaxBytes: 1000, Media: root.FS()}})
	if err != nil {
		t.Fatal(err)
	}
	chat := func(url string) (int, string) {
		raw, _ := json.Marshal([]any{map[string]any{"type": "image_url", "image_url": map[string]string{"url": url}}})
		w := post(handler, "/v1/chat/completions", fmt.Sprintf(`{"model":"qwen","messages":[{"role":"user","content":%s}],"max_tokens":2}`, raw))
		return w.Code, w.Body.String()
	}
	if code, body := chat("file://img/a.png"); code != http.StatusOK || seen.Image == nil || seen.Image.Bounds().Dx() != 12 || seen.Image.Bounds().Dy() != 9 {
		t.Fatalf("HTTP %d %s, image %v", code, body, seen.Image)
	}
	for url, want := range map[string]string{
		"file://../outside.png": "not allowed",
		"file:///etc/hosts":     "not allowed",
		"file://img/../a.png":   "not allowed",
		"file://":               "not allowed",
		"file://missing.png":    "does not exist",
		"file://link.png":       "does not exist",
		"file://big.png":        "exceeds 1000 bytes",
		"file://img":            "cannot be read",
	} {
		if code, body := chat(url); code != http.StatusBadRequest || !strings.Contains(body, want) {
			t.Errorf("%s: HTTP %d %s, want %q", url, code, body, want)
		}
	}
}
