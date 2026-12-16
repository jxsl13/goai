package serve

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"strings"
	"testing"
	"time"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// TestPublicAddr follows llama-server's server_addr_is_public.
func TestPublicAddr(t *testing.T) {
	for addr, want := range map[string]bool{
		"8.8.8.8": true, "1.1.1.1": true, "100.63.255.255": true, "100.128.0.0": true, "172.15.0.1": true,
		"172.32.0.1": true, "192.0.1.1": true, "198.17.0.1": true, "198.20.0.1": true, "223.255.255.255": true,
		"0.1.2.3": false, "10.0.0.1": false, "127.0.0.1": false, "224.0.0.1": false, "255.255.255.255": false,
		"100.64.0.1": false, "100.127.255.255": false, "169.254.169.254": false, "172.16.0.1": false,
		"172.31.255.255": false, "192.168.1.1": false, "192.0.0.8": false, "198.18.0.1": false, "198.19.255.255": false,
		"2001:4860:4860::8888": true, "2606:4700::1111": true,
		"::": false, "::1": false, "::127.0.0.1": false, "fc00::1": false, "fdff::1": false, "fe80::1": false,
		"fec0::1": false, "ff02::1": false, "fe80::1%en0": false, "2606:4700::1111%en0": false,
		"::ffff:127.0.0.1": false, "::ffff:8.8.8.8": true, "64:ff9b::10.0.0.1": false, "64:ff9b::8.8.8.8": true,
	} {
		if got := publicAddr(netip.MustParseAddr(addr)); got != want {
			t.Errorf("publicAddr(%s) = %v, want %v", addr, got, want)
		}
	}
}

func TestRemoteImageClient(t *testing.T) {
	image, err := base64.StdEncoding.DecodeString(strings.TrimPrefix(pngDataURL(t, 12, 9), "data:image/png;base64,"))
	if err != nil {
		t.Fatal(err)
	}
	host := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/a.png":
			w.Write(image)
		case "/moved.png":
			http.Redirect(w, r, "/a.png", http.StatusFound)
		case "/hop/1", "/hop/2", "/hop/3", "/hop/4", "/hop/5", "/hop/6":
			n := int(r.URL.Path[len("/hop/")] - '0')
			next := "/a.png"
			if n > 1 {
				next = fmt.Sprintf("/hop/%d", n-1)
			}
			http.Redirect(w, r, next, http.StatusFound)
		case "/big.png":
			w.Write(bytes.Repeat([]byte{1}, maxRemoteImageBytes+1))
		default:
			http.NotFound(w, r)
		}
	}))
	defer host.Close()

	// The test server listens on loopback, which the default client refuses.
	public := &Vision{Remote: RemoteImageClient(false)}
	if _, err := public.fetchImage(t.Context(), host.URL+"/a.png"); err == nil || !strings.Contains(err.Error(), "not a public address") {
		t.Fatalf("loopback fetch: %v", err)
	}
	private := &Vision{Remote: RemoteImageClient(true)}
	for path, want := range map[string]string{
		"/a.png": "", "/moved.png": "", "/hop/5": "", "/hop/6": "too many redirects", "/big.png": "more than", "/none.png": "HTTP 404",
	} {
		data, err := private.fetchImage(t.Context(), host.URL+path)
		if want == "" && (err != nil || !bytes.Equal(data, image)) {
			t.Errorf("%s: %d bytes, %v", path, len(data), err)
		}
		if want != "" && (err == nil || !strings.Contains(err.Error(), want)) {
			t.Errorf("%s: %v, want %q", path, err, want)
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
	text := testEngine(func(context.Context, gpu.BatchRequest) (Stream, error) { return &testStream{ids: []int{'t'}}, nil })
	handler, err := New(Config{Model: "qwen", Context: 4096, Vocabulary: 256, EOS: []int{0}, Tokenizer: bytesTokenizer{},
		Template: tpl, Engine: text, Vision: &Vision{Engine: images, Remote: RemoteImageClient(true)}})
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal([]any{map[string]any{"type": "image_url", "image_url": map[string]string{"url": host.URL + "/moved.png"}}})
	w := post(handler, "/v1/chat/completions", fmt.Sprintf(`{"model":"qwen","messages":[{"role":"user","content":%s}],"max_tokens":2}`, raw))
	if w.Code != http.StatusOK || seen.Image == nil || seen.Image.Bounds().Dx() != 12 {
		t.Fatalf("HTTP %d %s", w.Code, w.Body)
	}
}

// TestRemoteImageCancel checks that a chat request that ends while its
// image downloads also ends the download, rather than letting it run out
// the client's ten seconds.
func TestRemoteImageCancel(t *testing.T) {
	started, aborted := make(chan struct{}), make(chan struct{})
	host := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(started)
		select {
		case <-r.Context().Done():
			close(aborted)
		case <-time.After(5 * time.Second):
		}
	}))
	defer host.Close()
	tpl, err := nlp.NewChatTemplate("qwen35")
	if err != nil {
		t.Fatal(err)
	}
	images := testImageEngine(func(context.Context, ImageRequest) (Stream, error) {
		t.Error("the engine ran without an image")
		return nil, nil
	})
	text := testEngine(func(context.Context, gpu.BatchRequest) (Stream, error) { return &testStream{ids: []int{'t'}}, nil })
	handler, err := New(Config{Model: "qwen", Context: 4096, Vocabulary: 256, EOS: []int{0}, Tokenizer: bytesTokenizer{},
		Template: tpl, Engine: text, Vision: &Vision{Engine: images, Remote: RemoteImageClient(true)}})
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal([]any{map[string]any{"type": "image_url", "image_url": map[string]string{"url": host.URL + "/slow.png"}}})
	ctx, cancel := context.WithCancel(t.Context())
	req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/v1/chat/completions",
		strings.NewReader(fmt.Sprintf(`{"model":"qwen","messages":[{"role":"user","content":%s}],"max_tokens":2}`, raw)))
	go func() {
		<-started
		cancel()
	}()
	begin := time.Now()
	handler.ServeHTTP(httptest.NewRecorder(), req)
	select {
	case <-aborted:
	case <-time.After(2 * time.Second):
		t.Fatal("the image download outlived its request")
	}
	if elapsed := time.Since(begin); elapsed > 2*time.Second {
		t.Fatalf("the request took %v after cancellation", elapsed)
	}
}
