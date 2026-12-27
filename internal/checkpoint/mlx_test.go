package checkpoint

import (
	"bytes"
	"crypto/sha1"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// gitFile describes a file stored in Git, identified by its blob id.
func gitFile(name string, payload []byte) hfFile {
	return hfFile{Name: name, Size: int64(len(payload)),
		BlobID: fmt.Sprintf("%x", sha1.Sum(append([]byte(fmt.Sprintf("blob %d\x00", len(payload))), payload...)))}
}

// A repository without GGUF files that holds config.json and safetensors
// weights resolves to its MLX folder: the weights verified by SHA-256, the
// small files by Git blob id, other files left out, and the folder reused
// offline.
func TestHuggingFaceMLXFolder(t *testing.T) {
	payloads := map[string][]byte{
		"config.json":                      []byte(`{"model_type":"qwen3_5"}`),
		"tokenizer.json":                   []byte(`{"model":{"type":"BPE"}}`),
		"chat_template.jinja":              []byte("{{ messages }}"),
		"model-00001-of-00002.safetensors": bytes.Repeat([]byte{1}, 300),
		"model-00002-of-00002.safetensors": bytes.Repeat([]byte{2}, 200),
		"README.md":                        []byte("# readme"),
		"docs/extra.json":                  []byte("{}"),
	}
	index := hfIndex{Revision: testRevision}
	for name, payload := range payloads {
		if strings.HasSuffix(name, ".safetensors") {
			index.Files = append(index.Files, indexFile(name, payload))
		} else {
			index.Files = append(index.Files, gitFile(name, payload))
		}
	}
	served := map[string][]byte{}
	for name, payload := range payloads {
		served[name] = payload
	}
	var fetched []string
	hub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.URL.Path == "/api/models/owner/model" {
			json.NewEncoder(w).Encode(index)
			return
		}
		name, ok := strings.CutPrefix(req.URL.Path, "/owner/model/resolve/"+testRevision+"/")
		if payload, found := served[name]; ok && found {
			fetched = append(fetched, name)
			w.Write(payload)
			return
		}
		http.NotFound(w, req)
	}))
	defer hub.Close()

	r := resolver{cache: t.TempDir(), hub: hub.URL, http: hub.Client()}
	src := Source{Repo: "owner/model"}
	got, err := r.huggingFace(t.Context(), src)
	if err != nil {
		t.Fatal(err)
	}
	if want := filepath.Join(r.cache, "hf", "owner", "model", testRevision); got != want {
		t.Fatalf("folder %q, want %q", got, want)
	}
	slices.Sort(fetched)
	if want := []string{"chat_template.jinja", "config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "tokenizer.json"}; !slices.Equal(fetched, want) {
		t.Fatalf("fetched %v, want %v", fetched, want)
	}
	for _, name := range fetched {
		data, err := os.ReadFile(filepath.Join(got, name))
		if err != nil || !bytes.Equal(data, payloads[name]) {
			t.Fatalf("%s: %v", name, err)
		}
	}

	hub.Close()
	src.Offline = true
	if offline, err := r.huggingFace(t.Context(), src); err != nil || offline != got {
		t.Fatalf("offline: %q, %v", offline, err)
	}

	// Offline, a file missing from the cache fails without a request.
	if err := os.Remove(filepath.Join(got, "tokenizer.json")); err != nil {
		t.Fatal(err)
	}
	requests := len(fetched)
	if _, err := r.huggingFace(t.Context(), src); err == nil || !strings.Contains(err.Error(), "offline") || len(fetched) != requests {
		t.Fatalf("offline with a missing file: %v, %d new requests", err, len(fetched)-requests)
	}

	// An explicit quantization still asks for a GGUF file.
	if _, err := r.huggingFace(t.Context(), Source{Repo: "owner/model:Q4_K_M", Offline: true}); err == nil {
		t.Fatal("a quantization tag resolved to the MLX folder")
	}
}

// Every MLX file is checked against the index before it is kept, including
// the small files Git stores directly.
func TestHuggingFaceMLXFolderRejectsCorruptFiles(t *testing.T) {
	for _, corrupt := range []string{"config.json", "model.safetensors"} {
		t.Run(corrupt, func(t *testing.T) {
			payloads := map[string][]byte{"config.json": []byte(`{"a":1}`), "model.safetensors": bytes.Repeat([]byte{7}, 64)}
			index := hfIndex{Revision: testRevision, Files: []hfFile{
				gitFile("config.json", payloads["config.json"]), indexFile("model.safetensors", payloads["model.safetensors"]),
			}}
			hub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				if req.URL.Path == "/api/models/owner/model" {
					json.NewEncoder(w).Encode(index)
					return
				}
				name := filepath.Base(req.URL.Path)
				payload := slices.Clone(payloads[name])
				if name == corrupt {
					payload[len(payload)-1] ^= 1 // same size, different content
				}
				w.Write(payload)
			}))
			defer hub.Close()
			r := resolver{cache: t.TempDir(), hub: hub.URL, http: hub.Client()}
			_, err := r.huggingFace(t.Context(), Source{Repo: "owner/model"})
			if err == nil || !strings.Contains(err.Error(), corrupt) || !strings.Contains(err.Error(), "checksum") {
				t.Fatalf("err = %v, want a checksum error for %s", err, corrupt)
			}
			if _, err := os.Stat(filepath.Join(r.cache, "hf", "owner", "model", testRevision, corrupt)); err == nil {
				t.Fatal("kept the corrupt file")
			}
		})
	}
}

func TestMLXFilesNeedsConfigAndWeights(t *testing.T) {
	for _, tc := range []struct {
		names []string
		want  bool
	}{
		{[]string{"config.json", "model.safetensors"}, true},
		{[]string{"config.json"}, false},
		{[]string{"model.safetensors"}, false},
		{[]string{"sub/config.json", "model.safetensors"}, false},
	} {
		var files []hfFile
		for _, name := range tc.names {
			files = append(files, hfFile{Name: name})
		}
		if _, ok := mlxFiles(files); ok != tc.want {
			t.Errorf("%v: %t, want %t", tc.names, ok, tc.want)
		}
	}
}

// A streamed response without Content-Length that runs past the indexed size
// is rejected by its length.
func TestHuggingFaceMLXFolderRejectsLongStream(t *testing.T) {
	config := []byte(`{"a":1}`)
	weights := bytes.Repeat([]byte{7}, 64)
	index := hfIndex{Revision: testRevision, Files: []hfFile{gitFile("config.json", config), indexFile("model.safetensors", weights)}}
	hub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		switch filepath.Base(req.URL.Path) {
		case "model":
			json.NewEncoder(w).Encode(index)
		case "config.json":
			w.Write(config)
		default:
			w.(http.Flusher).Flush() // no Content-Length from here on
			w.Write(append(slices.Clone(weights), 0))
		}
	}))
	defer hub.Close()
	r := resolver{cache: t.TempDir(), hub: hub.URL, http: hub.Client()}
	if _, err := r.huggingFace(t.Context(), Source{Repo: "owner/model"}); err == nil || !strings.Contains(err.Error(), "downloaded 65 bytes, want 64") {
		t.Fatalf("err = %v, want a length error", err)
	}
}
