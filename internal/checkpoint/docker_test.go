package checkpoint

import (
	"context"
	"crypto/sha256"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestSplitDocker(t *testing.T) {
	for _, tc := range []struct{ value, repo, tag string }{
		{"gemma3", "ai/gemma3", "latest"},
		{"smollm2:135M-Q4_0", "ai/smollm2", "135M-Q4_0"},
		{"user/model.v2:q8", "user/model.v2", "q8"},
	} {
		repo, tag, err := splitDocker(tc.value)
		if err != nil || repo != tc.repo || tag != tc.tag {
			t.Errorf("%q: %q %q %v", tc.value, repo, tag, err)
		}
	}
	for _, bad := range []string{"", "ai/../x", "Upper", "ai/x:", "ai/x:a/b", "ai//x", "ai/x?y"} {
		if _, _, err := splitDocker(bad); err == nil {
			t.Errorf("%q accepted", bad)
		}
	}
	if err := (Source{Docker: "smollm2", Repo: "a/b"}).Validate(); err == nil {
		t.Error("accepted --docker-repo with --hf-repo")
	}
}

// The resolver follows llama-server's Docker Hub flow: a pull token for
// the repository, the image manifest, then the GGUF layer's blob, which
// its digest verifies.
func TestDockerModel(t *testing.T) {
	payload := testGGUF(7)
	digest := fmt.Sprintf("sha256:%X", sha256.Sum256(payload)) // registries may use upper case
	manifest := fmt.Sprintf(`{"layers":[{"mediaType":"application/vnd.docker.ai.license","digest":"sha256:%064d","size":1},
		{"mediaType":"application/vnd.docker.ai.gguf.v3","digest":%q,"size":%d}]}`, 0, digest, len(payload))
	blob := payload
	var paths []string
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		paths = append(paths, req.URL.Path)
		switch {
		case req.URL.Path == "/token":
			if req.URL.Query().Get("scope") != "repository:ai/smollm2:pull" || req.URL.Query().Get("service") != "registry.docker.io" {
				t.Errorf("token query %s", req.URL.RawQuery)
			}
			fmt.Fprint(w, `{"token":"pull-token"}`)
		case req.Header.Get("Authorization") != "Bearer pull-token":
			http.Error(w, "unauthorized", http.StatusUnauthorized)
		case req.URL.Path == "/v2/ai/smollm2/manifests/135M-Q4_0":
			if !strings.Contains(req.Header.Get("Accept"), "application/vnd.oci.image.manifest.v1+json") {
				t.Errorf("Accept %q", req.Header.Get("Accept"))
			}
			fmt.Fprint(w, manifest)
		case req.URL.Path == "/v2/ai/smollm2/blobs/"+strings.ToLower(digest):
			w.Write(blob)
		default:
			http.NotFound(w, req)
		}
	}))
	defer registry.Close()
	cache := t.TempDir()
	r := resolver{cache: cache, dockerAuth: registry.URL + "/token", dockerRegistry: registry.URL, http: registry.Client()}
	ctx := context.Background()
	source := Source{Docker: "smollm2:135M-Q4_0"}

	path, err := r.docker(ctx, source)
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(path); string(got) != string(payload) || path != filepath.Join(cache, "docker", "ai", "smollm2", "135M-Q4_0.gguf") {
		t.Fatalf("downloaded %q to %s", got, path)
	}
	if _, ok := VerifiedFingerprint(path); !ok {
		t.Error("the layer digest was not recorded as the file's identity")
	}

	// Offline uses the remembered layer without the network.
	paths = nil
	if got, err := r.docker(ctx, Source{Docker: source.Docker, Offline: true}); err != nil || got != path || len(paths) != 0 {
		t.Fatalf("offline: %s %v, requests %v", got, err, paths)
	}
	if _, err := r.docker(ctx, Source{Docker: "other", Offline: true}); err == nil {
		t.Fatal("offline resolved an uncached model")
	}

	// A tag moved to a same-size image is downloaded again.
	moved := testGGUF(9)
	movedDigest := fmt.Sprintf("sha256:%x", sha256.Sum256(moved))
	manifest = fmt.Sprintf(`{"layers":[{"mediaType":"application/vnd.docker.ai.gguf.v3","digest":%q,"size":%d}]}`, movedDigest, len(moved))
	// A failed refresh must leave the verified previous model available offline.
	digest, blob = movedDigest, testGGUF(8)
	if _, err := r.docker(ctx, source); err == nil || !strings.Contains(err.Error(), "checksum") {
		t.Fatalf("invalid replacement: %v", err)
	}
	offline := Source{Docker: source.Docker, Offline: true}
	if got, err := r.docker(ctx, offline); err != nil || got != path {
		t.Fatalf("previous model lost after failed refresh: %q, %v", got, err)
	}
	if data, err := os.ReadFile(path); err != nil || string(data) != string(payload) {
		t.Fatalf("failed refresh changed checkpoint: %v", err)
	}
	digest, blob = movedDigest, moved
	if got, err := r.docker(ctx, source); err != nil {
		t.Fatal(err)
	} else if data, _ := os.ReadFile(got); string(data) != string(moved) {
		t.Fatal("a moved tag reused the old file")
	}

	// A same-size edit with intact magic must not be trusted as verified.
	if err := os.WriteFile(path, payload, 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(path, time.Unix(1, 0), time.Unix(1, 0)); err != nil {
		t.Fatal(err)
	}
	if _, err := r.docker(ctx, offline); err == nil {
		t.Fatal("offline accepted a modified checkpoint")
	}
	if _, err := r.docker(ctx, source); err != nil {
		t.Fatal(err)
	}
	if data, err := os.ReadFile(path); err != nil || string(data) != string(moved) {
		t.Fatalf("online failed to repair checkpoint: %v", err)
	}
	paths = nil
	if _, err := r.docker(ctx, source); err != nil || len(paths) != 2 {
		t.Fatalf("cache hit: %v requests %v", err, paths)
	}
	// A blob that does not match its digest is rejected and not cached.
	os.Remove(path)
	blob = testGGUF(8)
	if _, err := r.docker(ctx, source); err == nil || !strings.Contains(err.Error(), "checksum") {
		t.Fatalf("corrupt blob: %v", err)
	}
	if _, err := os.Stat(path); err == nil {
		t.Fatal("kept a corrupt blob")
	}

	// A manifest without a GGUF layer, or with a bad digest, fails.
	manifest = `{"layers":[{"mediaType":"application/vnd.docker.ai.license","digest":"sha256:00","size":1}]}`
	if _, err := r.docker(ctx, source); err == nil || !strings.Contains(err.Error(), "no GGUF layer") {
		t.Fatalf("no GGUF layer: %v", err)
	}
	manifest = `{"layers":[{"mediaType":"application/vnd.docker.ai.gguf.v3","digest":"sha256:xyz","size":30}]}`
	if _, err := r.docker(ctx, source); err == nil || !strings.Contains(err.Error(), "invalid OCI digest") {
		t.Fatalf("bad digest: %v", err)
	}
}
