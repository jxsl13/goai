package checkpoint

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
)

const testRevision = "370f27d7550e0def9b39c1f16d3fbaa13aa67728"

func TestPickModel(t *testing.T) {
	files := []hfFile{
		{Name: "mmproj-Q4_K_M.gguf"},
		{Name: "folder/x-q4_k_m-00002-of-00002.gguf"},
		{Name: "folder/x-q4_k_m-00001-of-00002.gguf"},
		{Name: "a.F16.gguf"},
		{Name: "z-Q5_K_M.gguf"},
	}
	for _, tc := range []struct{ file, quant, want string }{
		{"", "", "folder/x-q4_k_m-00001-of-00002.gguf"},
		{"", "f16", "a.F16.gguf"},
		{"z-Q5_K_M.gguf", "F16", "z-Q5_K_M.gguf"},
	} {
		got, err := pickModel(files, tc.file, tc.quant)
		if err != nil || got != tc.want {
			t.Fatalf("file=%q quant=%q: got %q, %v", tc.file, tc.quant, got, err)
		}
	}
	if _, err := pickModel(files, "", "Q4"); err == nil {
		t.Fatal("an explicit unknown quantization must fail")
	}
	if _, err := shardFiles(files[1].Name); err == nil {
		t.Fatal("accepted a later shard as the entry point")
	}
}

func TestHuggingFaceShardsAndOffline(t *testing.T) {
	names := []string{"gguf/model-f16-00001-of-00002.gguf", "gguf/model-f16-00002-of-00002.gguf"}
	payloads := [][]byte{testGGUF(1), testGGUF(2)}
	index := hfIndex{Revision: testRevision}
	for i, name := range names {
		index.Files = append(index.Files, indexFile(name, payloads[i]))
	}
	requests := 0
	hub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		requests++
		if got := req.Header.Get("Authorization"); got != "Bearer test-token" {
			t.Errorf("missing HF auth: %q", got)
		}
		switch req.URL.Path {
		case "/api/models/owner/model":
			if req.URL.Query().Get("blobs") != "true" {
				t.Error("did not request LFS metadata")
			}
			json.NewEncoder(w).Encode(index)
		case "/owner/model/resolve/" + testRevision + "/" + names[0]:
			w.Write(payloads[0])
		case "/owner/model/resolve/" + testRevision + "/" + names[1]:
			w.Write(payloads[1])
		default:
			http.NotFound(w, req)
		}
	}))
	defer hub.Close()
	r := resolver{cache: t.TempDir(), hub: hub.URL, http: hub.Client()}
	src := Source{Repo: "owner/model:F16", Token: "test-token"}
	got, err := r.huggingFace(t.Context(), src)
	if err != nil {
		t.Fatal(err)
	}
	for i, name := range names {
		file := filepath.Join(r.cache, "hf", "owner", "model", testRevision, name)
		payload, err := os.ReadFile(file)
		if err != nil || !bytes.Equal(payload, payloads[i]) {
			t.Fatalf("shard %d: %v", i, err)
		}
		if i == 0 && got != file {
			t.Fatalf("first shard path %q, want %q", got, file)
		}
	}
	hub.Close()
	src.Offline = true
	offline, err := r.huggingFace(t.Context(), src)
	if err != nil || offline != got || requests != 3 {
		t.Fatalf("offline: path %q, err %v, requests %d", offline, err, requests)
	}
	firstDigest := sha256.Sum256(payloads[0])
	secondDigest := sha256.Sum256(payloads[1])
	expectedFingerprint := fmt.Sprintf("%x", sha256.Sum256(append(firstDigest[:], secondDigest[:]...)))
	if fingerprint, ok := VerifiedFingerprint(got); !ok || fingerprint != expectedFingerprint {
		t.Fatalf("verified shard fingerprint %q, want %q", fingerprint, expectedFingerprint)
	}
	secondPath := filepath.Join(filepath.Dir(got), filepath.Base(names[1]))
	if err := os.WriteFile(secondPath, []byte("GGUF changed"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, ok := VerifiedFingerprint(got); ok {
		t.Fatal("used the verified identity after a shard changed")
	}
}

func TestRejectInvalidDownload(t *testing.T) {
	payload := testGGUF(1)
	host := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Write(payload)
	}))
	defer host.Close()
	root := t.TempDir()
	dst := filepath.Join(root, "bad.gguf")
	r := resolver{http: host.Client()}
	err := r.fetchFile(t.Context(), dst, host.URL, "", int64(len(payload)), strings.Repeat("0", 64), false)
	if err == nil || !strings.Contains(err.Error(), "checksum mismatch") {
		t.Fatalf("expected checksum error, got %v", err)
	}
	files, err := os.ReadDir(root)
	if err != nil || len(files) != 0 {
		t.Fatalf("invalid download left files: %v, %v", files, err)
	}
}

func TestRedirectDropsHubCredentials(t *testing.T) {
	cdn := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.Header.Get("Authorization") != "" {
			t.Error("redirect forwarded the Hugging Face bearer token")
		}
		w.Write(testGGUF(0))
	}))
	defer cdn.Close()
	hub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if got := req.Header.Get("Authorization"); got != "Bearer test-token" {
			t.Errorf("missing Hugging Face bearer token: %q", got)
		}
		http.Redirect(w, req, cdn.URL, http.StatusFound)
	}))
	defer hub.Close()
	r := resolver{http: &http.Client{CheckRedirect: redirect}}
	if err := r.fetchFile(t.Context(), filepath.Join(t.TempDir(), "good.gguf"), hub.URL, "test-token", 0, "", false); err != nil {
		t.Fatal(err)
	}
}

func testGGUF(mark byte) []byte {
	p := make([]byte, 30)
	copy(p, "GGUF")
	p[29] = mark
	return p
}

func indexFile(name string, payload []byte) hfFile {
	f := hfFile{Name: name, Size: int64(len(payload))}
	f.LFS.SHA256 = fmt.Sprintf("%x", sha256.Sum256(payload))
	return f
}

func TestModelURLShards(t *testing.T) {
	host := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.URL.Query().Get("download") != "true" {
			t.Error("lost the direct download query")
		}
		switch req.URL.Path {
		case "/model-00001-of-00002.gguf":
			w.Write(testGGUF(1))
		case "/model-00002-of-00002.gguf":
			w.Write(testGGUF(2))
		default:
			http.NotFound(w, req)
		}
	}))
	defer host.Close()
	cache := t.TempDir()
	src := Source{URL: host.URL + "/model-00001-of-00002.gguf?download=true", Cache: cache}
	first, err := src.Resolve(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	second, err := os.ReadFile(filepath.Join(filepath.Dir(first), "model-00002-of-00002.gguf"))
	if err != nil || !bytes.Equal(second, testGGUF(2)) {
		t.Fatalf("direct URL did not load the complete split: %v", err)
	}
	host.Close()
	src.Offline = true
	if again, err := src.Resolve(t.Context()); err != nil || again != first {
		t.Fatalf("direct URL cache: got %q, %v", again, err)
	}
}

// TestBestSibling follows llama.cpp's find_best_sibling for mmproj files.
func TestBestSibling(t *testing.T) {
	files := func(names ...string) []hfFile {
		out := make([]hfFile, len(names))
		for i, name := range names {
			out[i] = hfFile{Name: name}
		}
		return out
	}
	for _, c := range []struct {
		files      []hfFile
		model, tag string
		want       string
	}{
		// The closest width to the model's Q4_K_M: Q8_0 over F16 and BF16.
		{files("m-Q4_K_M.gguf", "mmproj-F16.gguf", "mmproj-Q8_0.gguf", "mmproj-BF16.gguf"), "m-Q4_K_M.gguf", "", "mmproj-Q8_0.gguf"},
		{files("mmproj-dir/model-Q4.gguf", "mmproj-dir/other.gguf", "mmproj-dir/MMPROJ-Q8_0.GGUF"), "mmproj-dir/model-Q4.gguf", "", "mmproj-dir/MMPROJ-Q8_0.GGUF"},
		// An exact tag beats a closer width.
		{files("m-F16.gguf", "mmproj-Q8_0.gguf", "mmproj-F16.gguf"), "m-F16.gguf", "f16", "mmproj-F16.gguf"},
		{files("m-Q4_K_M.gguf", "mmproj-BF16.gguf", "mmproj-F16.gguf"), "m-Q4_K_M.gguf", "", "mmproj-BF16.gguf"},
		// The deepest directory shared with the model wins; other directories never match.
		{files("q4/m-Q4_K_M.gguf", "mmproj-Q8_0.gguf", "q4/mmproj-F16.gguf", "q8/mmproj-Q4_0.gguf"), "q4/m-Q4_K_M.gguf", "", "q4/mmproj-F16.gguf"},
		{files("q4/m-Q4_K_M.gguf", "q8/mmproj-Q4_0.gguf"), "q4/m-Q4_K_M.gguf", "", ""},
		{files("m-Q4_K_M.gguf", "mmproj-F16.txt"), "m-Q4_K_M.gguf", "", ""},
		// A tag, not the model's file name, sets the width to approach.
		{files("m-Q4_K_M.gguf", "mmproj-Q4_0.gguf", "mmproj-F16.gguf"), "m-Q4_K_M.gguf", "bf16", "mmproj-F16.gguf"},
		// A projector below the model's directory never pairs with it.
		{files("m-Q4_K_M.gguf", "sub/mmproj-F16.gguf", "a/b/mmproj-Q8_0.gguf"), "m-Q4_K_M.gguf", "", ""},
	} {
		got, ok := bestSibling(c.files, c.model, "mmproj", c.tag)
		if got.Name != c.want || ok != (c.want != "") {
			t.Errorf("%s %q: got %q (%v), want %q", c.model, c.tag, got.Name, ok, c.want)
		}
	}
	for name, want := range map[string]int{"a-Q4_K_M.gguf": 4, "a-BF16.gguf": 16, "a-IQ2_XXS.gguf": 2, "a.gguf": 0, "a-F16-00001-of-00002.gguf": 16} {
		if got := quantBits(name); got != want {
			t.Errorf("quantBits(%q) = %d, want %d", name, got, want)
		}
	}
}

func TestResolveSibling(t *testing.T) {
	model, projector := testGGUF(1), testGGUF(2)
	index := hfIndex{Revision: testRevision, Files: []hfFile{
		indexFile("m-Q4_K_M.gguf", model), indexFile("mmproj-F16.gguf", projector)}}
	var lookups atomic.Int32
	hub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		switch req.URL.Path {
		case "/api/models/owner/model":
			lookups.Add(1)
			json.NewEncoder(w).Encode(index)
		case "/owner/model/resolve/" + testRevision + "/m-Q4_K_M.gguf":
			w.Write(model)
		case "/owner/model/resolve/" + testRevision + "/mmproj-F16.gguf":
			w.Write(projector)
		default:
			http.NotFound(w, req)
		}
	}))
	defer hub.Close()
	r := resolver{cache: t.TempDir(), hub: hub.URL, http: hub.Client()}
	src := Source{Repo: "owner/model"}
	resolved, err := r.huggingFace(t.Context(), src)
	if err != nil {
		t.Fatal(err)
	}
	got, err := r.huggingFaceSibling(t.Context(), src, resolved, "mmproj")
	if err != nil {
		t.Fatal(err)
	}
	if payload, err := os.ReadFile(got); err != nil || !bytes.Equal(payload, projector) || filepath.Base(got) != "mmproj-F16.gguf" {
		t.Fatalf("sibling %q: %v", got, err)
	}
	if none, err := r.huggingFaceSibling(t.Context(), src, resolved, "mtp-"); err != nil || none != "" {
		t.Fatalf("missing sibling: %q, %v", none, err)
	}
	if none, err := (Source{Path: "local.gguf"}).ResolveSibling(t.Context(), "local.gguf", "mmproj"); err != nil || none != "" {
		t.Fatalf("local source: %q, %v", none, err)
	}

	if lookups.Load() != 1 {
		t.Fatalf("model and siblings made %d index requests", lookups.Load())
	}
	hub.Close()
	src.Offline = true
	src.Cache = r.cache
	if cached, err := src.ResolveSibling(t.Context(), resolved, "mmproj"); err != nil || cached != got {
		t.Fatalf("offline projector: %q, %v", cached, err)
	}
	if _, err := src.ResolveSibling(t.Context(), strings.Replace(resolved, testRevision, strings.Repeat("a", 40), 1), "mmproj"); err == nil {
		t.Fatal("paired a different model revision")
	}
	if err := os.Remove(got); err != nil {
		t.Fatal(err)
	}
	if _, err := r.huggingFaceSibling(t.Context(), src, resolved, "mmproj"); err == nil {
		t.Fatal("accepted missing offline projector")
	}
}

func TestModelCacheDirectory(t *testing.T) {
	override := t.TempDir()
	if got, err := cacheDir(override); err != nil || got != override {
		t.Fatalf("explicit cache directory: %q, %v", got, err)
	}
	base, err := os.UserCacheDir()
	if err != nil {
		t.Skip(err)
	}
	if got, err := cacheDir(""); err != nil || got != filepath.Join(base, "gollama") {
		t.Fatalf("default model cache directory: %q, %v", got, err)
	}
}
