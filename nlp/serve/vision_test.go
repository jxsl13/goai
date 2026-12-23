package serve

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"net/http"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

type testImageEngine func(context.Context, ImageRequest) (Stream, error)

func (e testImageEngine) SubmitImage(ctx context.Context, req ImageRequest) (Stream, error) {
	return e(ctx, req)
}

// testImageStream reports a prompt length that counts image tiles.
type testImageStream struct {
	testStream
	prompt int
}

func (s *testImageStream) PromptTokens() int { return s.prompt }

func pngDataURL(t *testing.T, w, h int) string {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for i := range img.Pix {
		img.Pix[i] = 200
	}
	img.Set(0, 0, color.RGBA{R: 1, A: 255})
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	return "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
}

// TestVisionChat checks how a chat image reaches the image engine and the
// requests the server refuses.
func TestVisionChat(t *testing.T) {
	tpl, err := nlp.NewChatTemplate("qwen35")
	if err != nil {
		t.Fatal(err)
	}
	var seen ImageRequest
	var texts int
	images := testImageEngine(func(_ context.Context, req ImageRequest) (Stream, error) {
		seen = req
		return &testImageStream{testStream{ids: []int{'o', 'k'}}, len(req.Prompt) + 100 + len(req.Suffix)}, nil
	})
	text := testEngine(func(context.Context, gpu.BatchRequest) (Stream, error) {
		texts++
		return &testStream{ids: []int{'t'}}, nil
	})
	config := Config{Model: "qwen", Context: 4096, Vocabulary: 256, EOS: []int{0}, Tokenizer: bytesTokenizer{},
		Template: tpl, Engine: text, Vision: &Vision{Engine: images, Start: "<VS>", End: "<VE>", MaxPixels: 10_000}}
	handler, err := New(config)
	if err != nil {
		t.Fatal(err)
	}
	chat := func(h http.Handler, content any, extra string) (int, string) {
		raw, err := json.Marshal(content)
		if err != nil {
			t.Fatal(err)
		}
		w := post(h, "/v1/chat/completions", fmt.Sprintf(`{"model":"qwen","messages":[{"role":"user","content":%s}],"max_tokens":5%s}`, raw, extra))
		return w.Code, w.Body.String()
	}
	part := func(url string) map[string]any {
		return map[string]any{"type": "image_url", "image_url": map[string]string{"url": url}}
	}
	url := pngDataURL(t, 40, 30)
	code, body := chat(handler, []any{map[string]string{"type": "text", "text": "Look: "}, part(url), map[string]string{"type": "text", "text": " What is it?"}}, "")
	if code != http.StatusOK {
		t.Fatalf("HTTP %d: %s", code, body)
	}
	prefix, suffix := bytesTokenizer{}.Decode(seen.Prompt), bytesTokenizer{}.Decode(seen.Suffix)
	if !strings.HasSuffix(prefix, "user\nLook: <VS>") || !strings.HasPrefix(suffix, "<VE> What is it?<|im_end|>") ||
		seen.Image.Bounds().Dx() != 40 || seen.Image.Bounds().Dy() != 30 || seen.MaxNew != 5 || texts != 0 {
		t.Fatalf("prefix %q, suffix %q, image %v, max %d, text calls %d", prefix, suffix, seen.Image.Bounds(), seen.MaxNew, texts)
	}
	var reply struct{ Usage usage }
	if err := json.Unmarshal([]byte(body), &reply); err != nil {
		t.Fatal(err)
	}
	if want := len(seen.Prompt) + 100 + len(seen.Suffix); reply.Usage.PromptTokens != want {
		t.Errorf("prompt tokens %d, want %d with the image tiles", reply.Usage.PromptTokens, want)
	}
	// Text-only chat stays on the text engine.
	if code, body := chat(handler, "plain", ""); code != http.StatusOK || texts != 1 {
		t.Fatalf("text chat: HTTP %d, %d text calls: %s", code, texts, body)
	}
	for _, c := range []struct {
		content any
		extra   string
		want    string
	}{
		{[]any{part(url), part(url)}, "", "one image per request"},
		{[]any{part("data:image/png;base64,!!!"), part(url)}, "", "one image per request"},
		{mediaSentinel, "", "reserved marker"},
		{[]any{map[string]string{"type": "text", "text": "⁣goai-"}, map[string]string{"type": "text", "text": "image⁣"}}, "", "reserved marker"},
		{[]any{part(url), map[string]string{"type": "text", "text": strings.Repeat("x", 4096)}}, "", "context length exceeded"},
		{[]any{part("https://example.com/cat.png")}, "", "not enabled"},
		{[]any{part("ftp://example.com/cat.png")}, "", "base64 data URL"},
		{[]any{part("file://cat.png")}, "", "--media-path"},
		{[]any{part("data:image/png;base64,!!!")}, "", "image_url"},
		{[]any{part(pngDataURL(t, 200, 60))}, "", "exceed the limit of 10000"},
		{[]any{map[string]string{"type": "text", "text": mediaSentinel}}, "", "reserved marker"},
		{[]any{part(url)}, `,"logprobs":true`, "logprobs are not supported with image input"},
		{[]any{map[string]any{"type": "input_audio"}}, "", "expected a text, image_url or input_audio part"},
	} {
		if code, body := chat(handler, c.content, c.extra); code != http.StatusBadRequest || !strings.Contains(body, c.want) {
			t.Errorf("%s: HTTP %d %s", c.want, code, body)
		}
	}
	if w := post(handler, "/v1/chat/completions", fmt.Sprintf(`{"model":"qwen","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":[{"type":"image_url","image_url":{"url":%q}}]}],"max_tokens":5}`, url)); w.Code != http.StatusBadRequest || !strings.Contains(w.Body.String(), "only user messages") {
		t.Errorf("assistant image: HTTP %d %s", w.Code, w.Body)
	}

	// A body over the 1 MiB text limit is accepted only with Vision.
	big := map[string]string{"type": "text", "text": strings.Repeat("a", 1<<20)}
	// It passes the body limit and then exceeds the context.
	if _, body := chat(handler, []any{big, part(url)}, ""); !strings.Contains(body, "context length exceeded") {
		t.Errorf("large vision body: %s", body[:min(len(body), 200)])
	}
	config.Vision = nil
	plain, err := New(config)
	if err != nil {
		t.Fatal(err)
	}
	if code, body := chat(plain, []any{big}, ""); code != http.StatusBadRequest || !strings.Contains(body, "too large") {
		t.Errorf("large body without vision: HTTP %d %s", code, body[:min(len(body), 200)])
	}
	if code, body := chat(plain, []any{part(url)}, ""); code != http.StatusBadRequest || !strings.Contains(body, "--mmproj") {
		t.Errorf("image without vision: HTTP %d %s", code, body)
	}
	config.Vision, config.Template = &Vision{Engine: images}, nil
	if _, err := New(config); err == nil {
		t.Error("vision without a chat template was accepted")
	}
}
