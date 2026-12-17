package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"
)

// TestMain lets the test binary stand in for a child llama.go.
func TestMain(m *testing.M) {
	if os.Getenv("GOAI_ROUTER_CHILD") == "1" {
		os.Exit(fakeChild(os.Args[1:]))
	}
	os.Exit(m.Run())
}

// fakeChild serves /health and echoes chat requests with the model name
// it was started for, after checking the router's bearer token.
func fakeChild(args []string) int {
	fs := flag.NewFlagSet("child", flag.ContinueOnError)
	model := fs.String("model", "", "")
	port := fs.String("port", "", "")
	host := fs.String("host", "", "")
	alias := fs.String("alias", "", "")
	temp := fs.String("temp", "", "")
	fs.String("hf-repo", "", "")
	fs.String("c", "", "")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if strings.Contains(*model, "crash") {
		return 3
	}
	key := "Bearer " + os.Getenv("LLAMA_API_KEY")
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) { _, _ = io.WriteString(w, `{"status":"ok"}`) })
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != key {
			http.Error(w, "Unauthorized", http.StatusUnauthorized)
			return
		}
		body, _ := io.ReadAll(r.Body)
		_ = json.NewEncoder(w).Encode(map[string]string{"alias": *alias, "path": r.URL.Path, "body": string(body), "temp": *temp, "args": strings.Join(args, " ")})
	})
	listener, err := net.Listen("tcp", net.JoinHostPort(*host, *port))
	if err != nil {
		return 4
	}
	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGTERM)
	go func() { <-stop; _ = listener.Close() }()
	_ = http.Serve(listener, mux)
	return 0
}

func testRouter(t *testing.T, max int, models ...*routedModel) (*modelRouter, *bytes.Buffer) {
	t.Helper()
	log := &syncBuffer{}
	r := &modelRouter{
		cfg:        routerSettings{max: max, autoload: true, defaultStopTimeout: 5 * time.Second, healthPollInterval: 10 * time.Millisecond, maxRequestBodyBytes: 1 << 20},
		executable: os.Args[0],
		childArgs:  []string{"--temp", "0.5"},
		childEnv:   append(os.Environ(), "GOAI_ROUTER_CHILD=1"),
		log:        log,
		models:     make(map[string]*routedModel),
	}
	for _, m := range models {
		r.add(m)
	}
	t.Cleanup(r.shutdown)
	return r, &log.Buffer
}

type syncBuffer struct {
	mu sync.Mutex
	bytes.Buffer
}

func (b *syncBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.Buffer.Write(p)
}

func routerPost(t *testing.T, h http.Handler, path, body string) (int, map[string]any) {
	t.Helper()
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, path, strings.NewReader(body)))
	var out map[string]any
	_ = json.Unmarshal(rec.Body.Bytes(), &out)
	return rec.Code, out
}

func routerStatusOf(t *testing.T, r *modelRouter, name string) string {
	t.Helper()
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.models[name].status
}

// TestRouterForwardsByModel starts children on demand, forwards with the
// child's own key, and evicts the least recently used idle model at
// --models-max, as llama-server's router.
func TestRouterForwardsByModel(t *testing.T) {
	r, log := testRouter(t, 1,
		&routedModel{name: "a", source: []string{"--model", "a.gguf"}},
		&routedModel{name: "b", source: []string{"--model", "b.gguf"}, preset: []string{"--temp=0.1"}})
	code, out := routerPost(t, r, "/v1/chat/completions", `{"model":"a","messages":[]}`)
	if code != http.StatusOK || out["alias"] != "a" || out["path"] != "/v1/chat/completions" || !strings.Contains(out["body"].(string), `"model":"a"`) {
		t.Fatalf("a: %d %v\n%s", code, out, log)
	}
	// The router's own options follow the preset, so they win.
	if out["temp"] != "0.5" {
		t.Fatalf("a temp %v", out["temp"])
	}
	code, out = routerPost(t, r, "/v1/completions", `{"model":"b","prompt":"x"}`)
	if code != http.StatusOK || out["alias"] != "b" || out["temp"] != "0.5" || !strings.Contains(out["args"].(string), "--temp=0.1 --temp 0.5") {
		t.Fatalf("b: %d %v", code, out)
	}
	if got := routerStatusOf(t, r, "a"); got != modelUnloaded {
		t.Fatalf("a is %s after b loaded at --models-max 1", got)
	}
	// GET routes name the model in the query.
	rec := httptest.NewRecorder()
	r.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/props?model=b", nil))
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"path":"/props"`) {
		t.Fatalf("GET /props: %d %s", rec.Code, rec.Body)
	}
	for _, c := range []struct {
		body string
		code int
	}{
		{`{"messages":[]}`, http.StatusBadRequest},
		{`{"model":"missing"}`, http.StatusBadRequest},
	} {
		if code, out := routerPost(t, r, "/v1/chat/completions", c.body); code != c.code {
			t.Errorf("%s: %d %v", c.body, code, out)
		}
	}
	rec = httptest.NewRecorder()
	r.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/models", nil))
	var list struct {
		Data []routerEntry `json:"data"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &list); err != nil || len(list.Data) != 2 || list.Data[0].Status.Value != modelUnloaded || list.Data[1].Status.Value != modelLoaded || !slices.Contains(list.Data[1].Status.Args, "--alias") {
		t.Fatalf("GET /models: %s", rec.Body)
	}
}

// TestRouterLoadUnloadAndFailure covers POST /models/load and /unload,
// --no-models-autoload and a child that exits while loading.
func TestRouterLoadUnloadAndFailure(t *testing.T) {
	r, log := testRouter(t, 0,
		&routedModel{name: "a", source: []string{"--model", "a.gguf"}},
		&routedModel{name: "bad", source: []string{"--model", "crash.gguf"}})
	r.cfg.autoload = false
	if code, out := routerPost(t, r, "/v1/chat/completions", `{"model":"a"}`); code != http.StatusBadRequest || !strings.Contains(out["error"].(map[string]any)["message"].(string), "not loaded") {
		t.Fatalf("autoload off: %d %v", code, out)
	}
	if code, out := routerPost(t, r, "/v1/chat/completions?autoload=true", `{"model":"a"}`); code != http.StatusOK || out["alias"] != "a" {
		t.Fatalf("?autoload=true: %d %v", code, out)
	}
	if code, _ := routerPost(t, r, "/models/load", `{"model":"a"}`); code != http.StatusBadRequest {
		t.Fatalf("loading a running model: %d", code)
	}
	if code, _ := routerPost(t, r, "/models/unload", `{"model":"a"}`); code != http.StatusOK {
		t.Fatalf("unload: %d", code)
	}
	deadline := time.Now().Add(10 * time.Second)
	for routerStatusOf(t, r, "a") != modelUnloaded {
		if time.Now().After(deadline) {
			t.Fatal("a did not unload")
		}
		time.Sleep(10 * time.Millisecond)
	}
	r.mu.Lock()
	failed, args := r.models["a"].failed, r.models["a"].args
	r.mu.Unlock()
	graceful := runtime.GOOS == "windows" || strings.Contains(log.String(), "a stopped (exit code 0)")
	if failed || len(args) == 0 || !graceful {
		t.Fatalf("a after unload: failed %v args %q\n%s", failed, args, log)
	}
	if code, _ := routerPost(t, r, "/models/unload", `{"model":"a"}`); code != http.StatusBadRequest {
		t.Fatalf("unloading a stopped model: %d", code)
	}
	if code, _ := routerPost(t, r, "/models/load", `{"model":"nope"}`); code != http.StatusNotFound {
		t.Fatalf("loading an unknown model: %d", code)
	}
	if code, out := routerPost(t, r, "/v1/chat/completions?autoload=1", `{"model":"bad"}`); code != http.StatusServiceUnavailable || !strings.Contains(out["error"].(map[string]any)["message"].(string), "exit code 3") {
		t.Fatalf("crashing child: %d %v", code, out)
	}
	r.mu.Lock()
	failed, exit := r.models["bad"].failed, r.models["bad"].exitCode
	r.mu.Unlock()
	if !failed || exit != 3 {
		t.Fatalf("bad: failed %v exit %d", failed, exit)
	}
}

// TestRouterModelLimitBusy refuses a load when every model is serving.
func TestRouterModelLimitBusy(t *testing.T) {
	r, _ := testRouter(t, 1,
		&routedModel{name: "a", source: []string{"--model", "a.gguf"}},
		&routedModel{name: "b", source: []string{"--model", "b.gguf"}})
	a, _, err := r.acquire(context.Background(), "a", true)
	if err != nil {
		t.Fatal(err)
	}
	if code, out := routerPost(t, r, "/v1/completions", `{"model":"b"}`); code != http.StatusServiceUnavailable || !strings.Contains(out["error"].(map[string]any)["message"].(string), "model limit reached") {
		t.Fatalf("b while a is busy: %d %v", code, out)
	}
	r.release(a)
	if code, out := routerPost(t, r, "/v1/completions", `{"model":"b"}`); code != http.StatusOK || out["alias"] != "b" {
		t.Fatalf("b after a is idle: %d %v", code, out)
	}
}

// TestRouterChildArgs drops the options the router keeps, under every
// spelling, and passes the rest on unchanged.
func TestRouterChildArgs(t *testing.T) {
	args := []string{"--host", "0.0.0.0", "--port=9000", "--reuse-port", "-c", "8192", "--api-key", "k", "--models-max", "2",
		"--no-models-autoload", "-a", "name", "--seed", "-1", "--jinja", "--models-dir=/m", "--cors-origins", "*", "-n", "64"}
	cfg, err := parseSettings(args, io.Discard, func(string) (string, bool) { return "", false })
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.router.enabled || cfg.router.max != 2 || cfg.router.autoload || cfg.router.dir != "/m" {
		t.Fatalf("router settings %+v", cfg.router)
	}
	got := childArgs(cfg.flags, cfg.args)
	want := []string{"-c", "8192", "--seed", "-1", "--jinja", "-n", "64"}
	if !slices.Equal(got, want) {
		t.Fatalf("child args %q, want %q", got, want)
	}
	env := childEnvironment([]string{"LLAMA_ARG_HOST=x", "LLAMA_ARG_REUSE_PORT=1", "LLAMA_API_KEY=k", "LLAMA_ARG_MODELS_DIR=/m", "LLAMA_ARG_CTX_SIZE=4", "HOME=/h"})
	if !slices.Equal(env, []string{"LLAMA_ARG_CTX_SIZE=4", "HOME=/h"}) {
		t.Fatalf("child env %q", env)
	}
	if _, err := parseSettings([]string{"--models-max", "-1"}, io.Discard, func(string) (string, bool) { return "", false }); err == nil {
		t.Fatal("negative --models-max accepted")
	}
}

// TestRouterPresets reads llama-server's INI presets: global and model
// sections, flag names, aliases and environment variable names as keys,
// router-only keys, and new models that name their own checkpoint.
func TestRouterPresets(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"top.gguf", "mmproj-x.gguf", "mtp-x.gguf", "notes.txt", "vis/vis-Q4_K_M.gguf", "vis/mmproj-F16.gguf", "big/big-00001-of-00002.gguf", "big/big-00002-of-00002.gguf"} {
		path := filepath.Join(dir, "models", name)
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	preset := filepath.Join(dir, "models.ini")
	if err := os.WriteFile(preset, []byte(`version = 1
; global
[*]
c = 8192
jinja = on
port = 1   # the router sets this
[top]
LLAMA_ARG_N_PREDICT = 64
load-on-startup = true
stop-timeout = 3
[owner/repo:q4_k_m]
temp = 0.2
[custom]
model = /x/custom.gguf
`), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := parseSettings([]string{"--models-dir", filepath.Join(dir, "models"), "--models-preset", preset}, io.Discard, func(k string) (string, bool) {
		if k == "LLAMA_CACHE" {
			return filepath.Join(dir, "cache"), true
		}
		return "", false
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := writeCachedModel(filepath.Join(dir, "cache"), "owner", "repo", "repo-Q4_K_M.gguf"); err != nil {
		t.Fatal(err)
	}
	r, err := newModelRouter(cfg, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"big", "custom", "owner/repo:Q4_K_M", "top", "vis"}; !slices.Equal(r.names, want) {
		t.Fatalf("models %q, want %q", r.names, want)
	}
	check := func(name string, source, preset []string) {
		t.Helper()
		m := r.models[name]
		if !slices.Equal(m.source, source) || !slices.Equal(m.preset, preset) {
			t.Errorf("%s: source %q preset %q, want %q %q", name, m.source, m.preset, source, preset)
		}
	}
	models := filepath.Join(dir, "models")
	global := []string{"--c=8192", "--jinja=true"}
	check("top", []string{"--model", filepath.Join(models, "top.gguf")}, append(slices.Clone(global), "--n-predict=64"))
	check("vis", []string{"--model", filepath.Join(models, "vis", "vis-Q4_K_M.gguf"), "--mmproj", filepath.Join(models, "vis", "mmproj-F16.gguf")}, global)
	check("big", []string{"--model", filepath.Join(models, "big", "big-00001-of-00002.gguf")}, global)
	check("owner/repo:Q4_K_M", []string{"--hf-repo", "owner/repo:Q4_K_M"}, append(slices.Clone(global), "--temp=0.2"))
	check("custom", nil, append(slices.Clone(global), "--model=/x/custom.gguf"))
	if top, vis := r.models["top"], r.models["vis"]; !top.loadOnStartup || top.stopTimeout != 3*time.Second || vis.loadOnStartup || vis.stopTimeout != 10*time.Second {
		t.Errorf("router keys: top %v %v, vis %v %v", top.loadOnStartup, top.stopTimeout, vis.loadOnStartup, vis.stopTimeout)
	}
	if err := r.validate(); err != nil {
		t.Fatal(err)
	}
	for _, bad := range []string{"[x]\nnot-an-option = 1\n", "[x]\ntemp = 0.1\n", "[x]\njinja = maybe\nmodel = m.gguf\n", "[x\n", "[x]\njust text\n", "[*]\ntemp = hot\n[y]\nmodel = m.gguf\n"} {
		if err := os.WriteFile(preset, []byte(bad), 0o644); err != nil {
			t.Fatal(err)
		}
		r, err := newModelRouter(cfg, io.Discard)
		if err == nil {
			err = r.validate()
		}
		if err == nil {
			t.Errorf("preset %q accepted", bad)
		}
	}
}

func writeCachedModel(cache, owner, repo, file string) error {
	dir := filepath.Join(cache, "hf", owner, repo, "0123456789abcdef0123456789abcdef01234567")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, file), []byte("x"), 0o644)
}

// TestRouterMemoryMargin unloads idle models until the new model's files
// and --models-memory-margin fit the free memory, and loads anyway when
// nothing is left to unload, as llama-server.
func TestRouterMemoryMargin(t *testing.T) {
	file := filepath.Join(t.TempDir(), "b.gguf")
	if err := os.WriteFile(file, make([]byte, 1<<20), 0o644); err != nil {
		t.Fatal(err)
	}
	r, _ := testRouter(t, 0,
		&routedModel{name: "a", source: []string{"--model", "a.gguf"}},
		&routedModel{name: "b", source: []string{"--model", "b.gguf"}, files: []string{file}})
	r.cfg.marginMiB = 4
	var free int64 = 6 << 20 // enough for b's file and the margin
	var mu sync.Mutex
	r.available = func() int64 {
		mu.Lock()
		defer mu.Unlock()
		return free
	}
	if code, _ := routerPost(t, r, "/v1/completions", `{"model":"a"}`); code != http.StatusOK {
		t.Fatal(code)
	}
	if code, _ := routerPost(t, r, "/v1/completions", `{"model":"b"}`); code != http.StatusOK || routerStatusOf(t, r, "a") != modelLoaded {
		t.Fatalf("b with room: %d, a %s", code, routerStatusOf(t, r, "a"))
	}
	if code, _ := routerPost(t, r, "/models/unload", `{"model":"b"}`); code != http.StatusOK {
		t.Fatal(code)
	}
	for routerStatusOf(t, r, "b") != modelUnloaded {
		time.Sleep(10 * time.Millisecond)
	}
	mu.Lock()
	free = 5 << 20 // b needs 1 MiB plus the 4 MiB margin plus a byte
	free--
	mu.Unlock()
	if code, _ := routerPost(t, r, "/v1/completions", `{"model":"b"}`); code != http.StatusOK || routerStatusOf(t, r, "a") != modelUnloaded {
		t.Fatalf("b without room: %d, a %s", code, routerStatusOf(t, r, "a"))
	}
	// Nothing idle is left to unload: a busy model stays and a loads anyway.
	b, _, err := r.acquire(context.Background(), "b", false)
	if err != nil {
		t.Fatal(err)
	}
	defer r.release(b)
	mu.Lock()
	free = 1
	mu.Unlock()
	if code, _ := routerPost(t, r, "/v1/completions", `{"model":"a"}`); code != http.StatusOK || routerStatusOf(t, r, "b") != modelLoaded {
		t.Fatalf("a: %d, b %s", code, routerStatusOf(t, r, "b"))
	}
}

func TestRouterRequestKeepsOriginalHandler(t *testing.T) {
	r := &modelRouter{models: make(map[string]*routedModel)}
	m := &routedModel{name: "test"}
	r.add(m)
	m.status = modelLoaded
	m.proxy = http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusAccepted) })
	active, proxy, err := r.acquire(t.Context(), m.name, false)
	if err != nil {
		t.Fatal(err)
	}
	defer r.release(active)
	m.proxy = nil
	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/", nil))
	if w.Code != http.StatusAccepted {
		t.Fatalf("status %d", w.Code)
	}
}
