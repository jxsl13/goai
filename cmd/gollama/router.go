package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/exec"
	"slices"
	"strconv"
	"sync"
	"syscall"
	"time"
)

// routerSettings are llama-server's router options. Without a model,
// llama-server and gollama serve every model they find, each in a child
// process started on demand.
type routerSettings struct {
	enabled             bool
	dir, presetFile     string
	max, marginMiB      int
	autoload            bool
	defaultStopTimeout  time.Duration
	healthPollInterval  time.Duration
	maxRequestBodyBytes int64
}

// Model states, as llama-server's GET /models reports them.
const (
	modelUnloaded  = "unloaded"
	modelLoading   = "loading"
	modelLoaded    = "loaded"
	modelUnloading = "unloading"
)

// routedModel is one model the router can serve.
type routedModel struct {
	name          string
	path          string   // the GGUF of a --models-dir entry
	source        []string // child arguments naming the checkpoint
	preset        []string // child arguments from --models-preset
	env           []string // environment variables from --models-preset
	files         []string // files whose sizes estimate what a load needs
	loadOnStartup bool
	stopTimeout   time.Duration

	// Guarded by modelRouter.mu.
	status   string
	args     []string
	failed   bool
	exitCode int
	loadErr  error
	active   int
	lastUsed time.Time
	cmd      *exec.Cmd
	stopping bool
	ready    chan struct{} // closed when the current load ends
	loadDone bool
	exited   chan struct{} // closed when the current process exits
	proxy    http.Handler
}

// modelRouter forwards each request to a child gollama that serves the
// requested model, starting and stopping children as llama-server does.
type modelRouter struct {
	cfg        routerSettings
	executable string
	childArgs  []string // the router's own arguments for every child
	childEnv   []string
	log        io.Writer
	available  func() int64 // free memory in bytes, or 0 if unknown
	created    int64

	mu     sync.Mutex
	models map[string]*routedModel
	names  []string
}

var (
	errModelLimit     = errors.New("model limit reached, try again later")
	errModelNotLoaded = errors.New("model is not loaded")
)

// routerModelError is a client error naming a model the router lacks.
type routerModelError struct{ message string }

func (e routerModelError) Error() string { return e.message }

func (r *modelRouter) add(m *routedModel) {
	m.status = modelUnloaded
	if m.stopTimeout == 0 {
		m.stopTimeout = r.cfg.defaultStopTimeout
	}
	if _, ok := r.models[m.name]; !ok {
		r.names = append(r.names, m.name)
	}
	r.models[m.name] = m
	slices.Sort(r.names)
}

// acquire returns the loaded model for a request, loading it first when
// autoload allows. The caller must release it.
func (r *modelRouter) acquire(ctx context.Context, name string, autoload bool) (*routedModel, http.Handler, error) {
	if name == "" {
		return nil, nil, routerModelError{"model name is missing from the request"}
	}
	for {
		r.mu.Lock()
		m := r.models[name]
		if m == nil {
			r.mu.Unlock()
			return nil, nil, routerModelError{fmt.Sprintf("model '%s' not found", name)}
		}
		var wait chan struct{}
		switch m.status {
		case modelLoaded:
			m.active++
			m.lastUsed = time.Now()
			// A child can exit while the request is in flight. Keep
			// this generation's handler even if the model reloads.
			proxy := m.proxy
			r.mu.Unlock()
			return m, proxy, nil
		case modelUnloading:
			wait = m.exited
		case modelUnloaded:
			if !autoload {
				r.mu.Unlock()
				return nil, nil, errModelNotLoaded
			}
			r.startLoad(m)
			wait = m.ready
		case modelLoading:
			wait = m.ready
		}
		r.mu.Unlock()
		select {
		case <-wait:
		case <-ctx.Done():
			return nil, nil, ctx.Err()
		}
		r.mu.Lock()
		failed := m.status == modelUnloaded && (m.failed || m.loadErr != nil)
		loadErr, code := m.loadErr, m.exitCode
		r.mu.Unlock()
		if failed {
			if loadErr != nil {
				return nil, nil, loadErr
			}
			return nil, nil, fmt.Errorf("model '%s' failed to load (exit code %d)", name, code)
		}
	}
}

func (r *modelRouter) release(m *routedModel) {
	r.mu.Lock()
	m.active--
	m.lastUsed = time.Now()
	r.mu.Unlock()
}

// startLoad marks m loading and starts it in the background. r.mu is held.
func (r *modelRouter) startLoad(m *routedModel) {
	m.status, m.failed, m.exitCode, m.loadErr, m.stopping = modelLoading, false, 0, nil, false
	m.ready, m.loadDone = make(chan struct{}), false
	m.lastUsed = time.Now()
	go r.run(m)
}

// endLoad closes m.ready once per load. r.mu is held.
func (m *routedModel) endLoad() {
	if !m.loadDone {
		m.loadDone = true
		close(m.ready)
	}
}

func (r *modelRouter) run(m *routedModel) {
	fail := func(err error) {
		r.mu.Lock()
		m.status, m.loadErr = modelUnloaded, err
		m.endLoad()
		r.mu.Unlock()
		fmt.Fprintf(atLevel(r.log, logError), "router: %s: %v\n", m.name, err)
	}
	if err := r.makeRoom(m); err != nil {
		fail(err)
		return
	}
	port, err := freePort()
	if err != nil {
		fail(err)
		return
	}
	key, err := childKey()
	if err != nil {
		fail(err)
		return
	}
	args := r.argsFor(m, port)
	cmd := exec.Command(r.executable, args...)
	cmd.Env = append(append(slices.Clone(r.childEnv), m.env...), "LLAMA_API_KEY="+key)
	out := &prefixWriter{w: r.log, prefix: "[" + m.name + "] "}
	cmd.Stdout, cmd.Stderr = out, out
	if err := cmd.Start(); err != nil {
		fail(fmt.Errorf("start %s: %w", m.name, err))
		return
	}
	exited := make(chan struct{})
	r.mu.Lock()
	m.cmd, m.exited, m.args = cmd, exited, append([]string{r.executable}, args...)
	if m.stopping {
		r.stop(m)
	}
	r.mu.Unlock()
	fmt.Fprintf(r.log, "router: loading %s on port %d\n", m.name, port)
	go func() {
		err := cmd.Wait()
		out.flush()
		r.exitedProcess(m, cmd, err)
	}()
	target := &url.URL{Scheme: "http", Host: net.JoinHostPort("127.0.0.1", strconv.Itoa(port))}
	client := &http.Client{Timeout: 2 * time.Second}
	for {
		select {
		case <-exited:
			return
		case <-time.After(r.cfg.healthPollInterval):
		}
		res, err := client.Get(target.String() + "/health")
		if err != nil {
			continue
		}
		_, _ = io.Copy(io.Discard, res.Body)
		_ = res.Body.Close()
		if res.StatusCode != http.StatusOK {
			continue
		}
		r.mu.Lock()
		if m.cmd == cmd && m.status == modelLoading {
			m.endLoad()
			m.status, m.proxy, m.lastUsed = modelLoaded, childProxy(target, key), time.Now()
			fmt.Fprintf(r.log, "router: %s loaded\n", m.name)
		}
		r.mu.Unlock()
		return
	}
}

// argsFor renders a child's arguments: the checkpoint, the preset, the
// router's own options (which take precedence, as in llama-server) and
// the loopback address the router forwards to.
func (r *modelRouter) argsFor(m *routedModel, port int) []string {
	args := slices.Concat(m.source, m.preset, r.childArgs)
	return append(args, "--host", "127.0.0.1", "--port", strconv.Itoa(port), "--alias", m.name)
}

func (r *modelRouter) exitedProcess(m *routedModel, cmd *exec.Cmd, err error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if m.cmd != cmd {
		return
	}
	code := 0
	if exit := (*exec.ExitError)(nil); errors.As(err, &exit) {
		code = exit.ExitCode()
	} else if err != nil {
		code = -1
	}
	if !m.stopping && (code != 0 || m.status == modelLoading) {
		m.failed, m.exitCode = true, code
	}
	m.status, m.cmd, m.proxy = modelUnloaded, nil, nil
	m.endLoad()
	close(m.exited)
	fmt.Fprintf(r.log, "router: %s stopped (exit code %d)\n", m.name, code)
}

// stop asks a child to exit and kills it after its stop timeout. r.mu is
// held.
func (r *modelRouter) stop(m *routedModel) {
	m.stopping = true
	if m.cmd == nil {
		return // run signals the child once it has started
	}
	m.status = modelUnloading
	cmd, exited, timeout := m.cmd, m.exited, m.stopTimeout
	terminate(cmd)
	go func() {
		select {
		case <-exited:
		case <-time.After(timeout):
			_ = cmd.Process.Kill()
		}
	}()
}

// makeRoom unloads idle models, least recently used first, until m fits
// --models-max and, with --models-memory-margin, the free memory.
func (r *modelRouter) makeRoom(m *routedModel) error {
	for {
		r.mu.Lock()
		running := 0
		var unloading chan struct{}
		for _, other := range r.models {
			if other == m || other.status == modelUnloaded {
				continue
			}
			running++
			if other.status == modelUnloading {
				unloading = other.exited
			}
		}
		full := r.cfg.max > 0 && running >= r.cfg.max
		if !full && r.cfg.marginMiB > 0 && r.available != nil {
			r.mu.Unlock()
			free := r.available()
			r.mu.Lock()
			full = free > 0 && free < fileBytes(m.files)+int64(r.cfg.marginMiB)<<20
			if full && r.lruIdle(m) == nil && unloading == nil {
				// As llama-server: load anyway and let the child size itself.
				r.mu.Unlock()
				return nil
			}
		}
		if !full {
			r.mu.Unlock()
			return nil
		}
		victim := r.lruIdle(m)
		if victim != nil {
			fmt.Fprintf(r.log, "router: unloading %s to make room for %s\n", victim.name, m.name)
			r.stop(victim)
			unloading = victim.exited
		}
		r.mu.Unlock()
		if unloading == nil {
			return errModelLimit
		}
		<-unloading
	}
}

// lruIdle returns the least recently used loaded model without requests.
// r.mu is held.
func (r *modelRouter) lruIdle(except *routedModel) *routedModel {
	var victim *routedModel
	for _, other := range r.models {
		if other == except || other.status != modelLoaded || other.active != 0 {
			continue
		}
		if victim == nil || other.lastUsed.Before(victim.lastUsed) {
			victim = other
		}
	}
	return victim
}

// terminate asks a child to shut down; where SIGTERM cannot be sent, as
// on Windows, it kills the child.
func terminate(cmd *exec.Cmd) {
	if err := cmd.Process.Signal(syscall.SIGTERM); err != nil {
		_ = cmd.Process.Kill()
	}
}

func fileBytes(paths []string) int64 {
	var total int64
	for _, path := range paths {
		if info, err := os.Stat(path); err == nil {
			total += info.Size()
		}
	}
	return total
}

func freePort() (int, error) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer listener.Close()
	return listener.Addr().(*net.TCPAddr).Port, nil
}

// childKey makes the bearer token that only the router knows, so other
// local processes cannot use a child's loopback port.
func childKey() (string, error) {
	var b [24]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	return hex.EncodeToString(b[:]), nil
}

func childProxy(target *url.URL, key string) http.Handler {
	return &httputil.ReverseProxy{
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.SetURL(target)
			pr.Out.Header.Set("Authorization", "Bearer "+key)
		},
		FlushInterval: -1, // forward streamed tokens at once
		ErrorHandler: func(w http.ResponseWriter, _ *http.Request, err error) {
			writeRouterError(w, http.StatusBadGateway, "server_error", "model instance unavailable: "+err.Error())
		},
	}
}

// ServeHTTP serves the router's model management routes and forwards
// everything else to the requested model.
func (r *modelRouter) ServeHTTP(w http.ResponseWriter, req *http.Request) {
	switch {
	case (req.URL.Path == "/health" || req.URL.Path == "/v1/health") && req.Method == http.MethodGet:
		writeJSONResponse(w, http.StatusOK, map[string]string{"status": "ok"})
	case (req.URL.Path == "/models" || req.URL.Path == "/v1/models") && req.Method == http.MethodGet:
		writeJSONResponse(w, http.StatusOK, r.list())
	case req.URL.Path == "/models/load" && req.Method == http.MethodPost:
		r.manage(w, req, true)
	case req.URL.Path == "/models/unload" && req.Method == http.MethodPost:
		r.manage(w, req, false)
	default:
		r.forward(w, req)
	}
}

func (r *modelRouter) manage(w http.ResponseWriter, req *http.Request, load bool) {
	var body struct {
		Model string `json:"model"`
	}
	if err := json.NewDecoder(io.LimitReader(req.Body, 1<<20)).Decode(&body); err != nil {
		writeRouterError(w, http.StatusBadRequest, "invalid_request_error", "invalid JSON body: "+err.Error())
		return
	}
	r.mu.Lock()
	m := r.models[body.Model]
	var message string
	switch {
	case m == nil:
		r.mu.Unlock()
		writeRouterError(w, http.StatusNotFound, "not_found_error", "model is not found")
		return
	case load && m.status != modelUnloaded:
		message = "model is already running"
	case !load && m.status != modelLoaded && m.status != modelLoading:
		message = "model is not running"
	case load:
		r.startLoad(m)
	default:
		r.stop(m)
	}
	r.mu.Unlock()
	if message != "" {
		writeRouterError(w, http.StatusBadRequest, "invalid_request_error", message)
		return
	}
	writeJSONResponse(w, http.StatusOK, map[string]bool{"success": true})
}

// forward routes by the JSON body's "model" field, or the "model" query
// parameter for requests without one, as llama-server does.
func (r *modelRouter) forward(w http.ResponseWriter, req *http.Request) {
	name := req.URL.Query().Get("model")
	var body []byte
	if req.Body != nil && req.Method != http.MethodGet && req.Method != http.MethodHead {
		var err error
		body, err = io.ReadAll(io.LimitReader(req.Body, r.cfg.maxRequestBodyBytes+1))
		if err != nil {
			writeRouterError(w, http.StatusBadRequest, "invalid_request_error", "read request: "+err.Error())
			return
		}
		if int64(len(body)) > r.cfg.maxRequestBodyBytes {
			writeRouterError(w, http.StatusRequestEntityTooLarge, "invalid_request_error", "request body too large")
			return
		}
		var fields struct {
			Model *string `json:"model"`
		}
		if json.Unmarshal(body, &fields) == nil && fields.Model != nil {
			name = *fields.Model
		}
	}
	autoload := r.cfg.autoload
	if value := req.URL.Query().Get("autoload"); value != "" {
		autoload = value == "true" || value == "1"
	}
	m, proxy, err := r.acquire(req.Context(), name, autoload)
	if err != nil {
		var missing routerModelError
		switch {
		case errors.As(err, &missing), errors.Is(err, errModelNotLoaded):
			writeRouterError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
			writeRouterError(w, http.StatusServiceUnavailable, "unavailable_error", err.Error())
		default:
			writeRouterError(w, http.StatusServiceUnavailable, "unavailable_error", err.Error())
		}
		return
	}
	defer r.release(m)
	if body != nil {
		req.Body = io.NopCloser(bytes.NewReader(body))
		req.ContentLength = int64(len(body))
	}
	proxy.ServeHTTP(w, req)
}

type routerStatus struct {
	Value    string   `json:"value"`
	Args     []string `json:"args,omitempty"`
	Failed   bool     `json:"failed,omitempty"`
	ExitCode *int     `json:"exit_code,omitempty"`
}

type routerEntry struct {
	ID      string       `json:"id"`
	Object  string       `json:"object"`
	OwnedBy string       `json:"owned_by"`
	Created int64        `json:"created"`
	Path    string       `json:"path,omitempty"`
	Status  routerStatus `json:"status"`
}

func (r *modelRouter) list() any {
	r.mu.Lock()
	defer r.mu.Unlock()
	data := make([]routerEntry, 0, len(r.names))
	for _, name := range r.names {
		m := r.models[name]
		status := routerStatus{Value: m.status, Args: m.args, Failed: m.failed}
		if m.failed {
			code := m.exitCode
			status.ExitCode = &code
		}
		data = append(data, routerEntry{ID: name, Object: "model", OwnedBy: "goai", Created: r.created, Path: m.path, Status: status})
	}
	return struct {
		Object string        `json:"object"`
		Data   []routerEntry `json:"data"`
	}{"list", data}
}

// shutdown stops every child and waits for them to exit.
func (r *modelRouter) shutdown() {
	r.mu.Lock()
	var waits []chan struct{}
	for _, m := range r.models {
		if m.status != modelUnloaded {
			r.stop(m)
			if m.exited != nil && m.cmd != nil {
				waits = append(waits, m.exited)
			}
		}
	}
	r.mu.Unlock()
	for _, wait := range waits {
		<-wait
	}
}

func writeRouterError(w http.ResponseWriter, status int, kind, message string) {
	writeJSONResponse(w, status, map[string]any{"error": map[string]any{"code": status, "message": message, "type": kind}})
}

// prefixWriter labels each line of a child's output with its model.
type prefixWriter struct {
	mu      sync.Mutex
	w       io.Writer
	prefix  string
	partial []byte
}

func (p *prefixWriter) Write(b []byte) (int, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.partial = append(p.partial, b...)
	for {
		i := bytes.IndexByte(p.partial, '\n')
		if i < 0 {
			break
		}
		fmt.Fprintf(p.w, "%s%s\n", p.prefix, p.partial[:i])
		p.partial = p.partial[i+1:]
	}
	return len(b), nil
}

func (p *prefixWriter) flush() {
	p.mu.Lock()
	defer p.mu.Unlock()
	if len(p.partial) != 0 {
		fmt.Fprintf(p.w, "%s%s\n", p.prefix, p.partial)
		p.partial = nil
	}
}
