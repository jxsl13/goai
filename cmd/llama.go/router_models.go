package main

import (
	"bufio"
	"context"
	"crypto/tls"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/jxsl13/goai/internal/checkpoint"
	"github.com/jxsl13/goai/internal/hwprobe"
)

// routerReserved are the options the router keeps to itself: its address,
// credentials and model sources. Children listen on loopback with a key
// of their own, as llama-server's unset_reserved_args.
var routerReserved = []string{
	"host", "port", "api-key", "api-key-file", "ssl-key-file", "ssl-cert-file", "api-prefix",
	"cors-origins", "cors-methods", "cors-headers", "cors-credentials", "no-cors-credentials",
	"alias", "models-dir", "models-preset", "models-max", "models-memory-margin",
	"models-autoload", "no-models-autoload",
}

// routerReservedEnv are the reserved options' environment variables, which
// children must not inherit.
func routerReservedEnv() []string {
	env := []string{"LLAMA_API_KEY"}
	for _, option := range settingOptions {
		if option.env != "" && slices.Contains(routerReserved, option.name) {
			env = append(env, option.env)
		}
	}
	return env
}

// canonicalFlag returns the flag name an alias stands for.
func canonicalFlag(name string) string {
	for _, option := range settingOptions {
		if slices.Contains(option.aliases, name) {
			return option.name
		}
	}
	return name
}

// reservedFlag reports whether a flag, under any of its spellings, is
// one the router keeps to itself.
func reservedFlag(name string) bool {
	return slices.Contains(routerReserved, canonicalFlag(name))
}

func isBoolFlag(f *flag.Flag) bool {
	b, ok := f.Value.(interface{ IsBoolFlag() bool })
	return ok && b.IsBoolFlag()
}

// childArgs returns the router's arguments without the reserved options.
func childArgs(fs *flag.FlagSet, args []string) []string {
	var out []string
	args = joinLayerRange(args)
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--" || !strings.HasPrefix(arg, "-") || arg == "-" {
			out = append(out, args[i:]...)
			break
		}
		name, _, hasValue := strings.Cut(strings.TrimLeft(arg, "-"), "=")
		f := fs.Lookup(name)
		takesValue := f != nil && !isBoolFlag(f) && !hasValue
		if f != nil && reservedFlag(name) {
			if takesValue {
				i++
			}
			continue
		}
		out = append(out, arg)
		if takesValue && i+1 < len(args) {
			i++
			out = append(out, args[i])
		}
	}
	return out
}

func childEnvironment(environ []string) []string {
	reserved := routerReservedEnv()
	var env []string
	for _, kv := range environ {
		name, _, _ := strings.Cut(kv, "=")
		if !slices.Contains(reserved, name) {
			env = append(env, kv)
		}
	}
	return env
}

// modelsFromDir lists --models-dir as llama-server does: each GGUF at the
// top level is a model named after the file, and each subdirectory is a
// model named after the directory, with its first shard, its "mmproj"
// projector and its draft sidecar.
func modelsFromDir(dir string) ([]*routedModel, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("llama.go: --models-dir: %w", err)
	}
	isDraft := func(name string) bool {
		return strings.HasPrefix(name, "mtp-") || strings.HasPrefix(name, "dspark-") || strings.HasPrefix(name, "dflash-")
	}
	var models []*routedModel
	// Follow links, as std::filesystem::is_regular_file does.
	stat := func(path string) (isDir, isFile bool) {
		info, err := os.Stat(path)
		return err == nil && info.IsDir(), err == nil && info.Mode().IsRegular()
	}
	for _, entry := range entries {
		path := filepath.Join(dir, entry.Name())
		if isDir, _ := stat(path); isDir {
			sub, err := os.ReadDir(path)
			if err != nil {
				continue
			}
			var model, shard, mmproj string
			for _, file := range sub {
				name := file.Name()
				if _, isFile := stat(filepath.Join(path, name)); !isFile || !strings.HasSuffix(name, ".gguf") {
					continue
				}
				switch {
				case strings.Contains(name, "mmproj"):
					mmproj = filepath.Join(path, name)
				case isDraft(name):
					// llama.go drafts with --spec-draft-model only under
					// --spec-type draft-simple; MTP heads sit in the model.
				case strings.Contains(name, "-00001-of-"):
					shard = filepath.Join(path, name)
				default:
					model = filepath.Join(path, name)
				}
			}
			if shard != "" {
				model = shard
			}
			if model == "" {
				continue
			}
			m := &routedModel{name: entry.Name(), path: model, source: []string{"--model", model}, files: []string{model}}
			if mmproj != "" {
				m.source = append(m.source, "--mmproj", mmproj)
				m.files = append(m.files, mmproj)
			}
			models = append(models, m)
			continue
		}
		name := entry.Name()
		if _, isFile := stat(path); !isFile || !strings.HasSuffix(name, ".gguf") || strings.Contains(name, "mmproj") || isDraft(name) {
			continue
		}
		models = append(models, &routedModel{name: strings.TrimSuffix(name, ".gguf"), path: path, source: []string{"--model", path}, files: []string{path}})
	}
	return models, nil
}

// iniSection is one [section] of a --models-preset file.
type iniSection struct {
	name    string
	options [][2]string
}

var (
	iniKey = regexp.MustCompile(`^[a-zA-Z_][a-zA-Z0-9_.-]*$`)
	iniTag = regexp.MustCompile(`(?i)[-.]([A-Z0-9_]+)$`)
)

// parseINI reads llama-server's preset format: [section] headers,
// key = value lines and comments from ; or # to the end of the line.
func parseINI(r io.Reader) ([]iniSection, error) {
	sections := []iniSection{{}}
	scanner := bufio.NewScanner(r)
	for line := 1; scanner.Scan(); line++ {
		text := strings.TrimSpace(scanner.Text())
		if i := strings.IndexAny(text, ";#"); i >= 0 {
			text = strings.TrimSpace(text[:i])
		}
		if text == "" {
			continue
		}
		if strings.HasPrefix(text, "[") {
			if !strings.HasSuffix(text, "]") || strings.Contains(text[1:len(text)-1], "]") {
				return nil, fmt.Errorf("line %d: invalid section header", line)
			}
			sections = append(sections, iniSection{name: canonicalPresetName(strings.TrimSpace(text[1 : len(text)-1]))})
			continue
		}
		key, value, ok := strings.Cut(text, "=")
		key, value = strings.TrimSpace(key), strings.TrimSpace(value)
		if !ok || !iniKey.MatchString(key) {
			return nil, fmt.Errorf("line %d: want key = value", line)
		}
		last := &sections[len(sections)-1]
		last.options = append(last.options, [2]string{key, value})
	}
	return sections, scanner.Err()
}

// canonicalPresetName upper-cases a repo:tag section's tag, as llama-server.
func canonicalPresetName(name string) string {
	if name == "*" {
		return name
	}
	i := strings.LastIndexByte(name, ':')
	if i < 0 {
		return name
	}
	tag := name[i+1:]
	if m := iniTag.FindStringSubmatch(tag); m != nil {
		tag = m[1]
	}
	return name[:i+1] + strings.ToUpper(tag)
}

// presetOptions are the preset keys that configure the router itself.
type presetOptions struct {
	args, env     []string
	loadOnStartup *bool
	stopTimeout   time.Duration
	model         bool // the section names its own checkpoint
}

// renderPreset turns preset keys into child arguments. A key is a flag
// name, an alias or an environment variable, as in llama-server.
func renderPreset(fs *flag.FlagSet, section iniSection) (presetOptions, error) {
	var out presetOptions
	envName := make(map[string]string)
	for _, option := range settingOptions {
		if option.env != "" {
			envName[option.env] = option.name
		}
	}
	for _, kv := range section.options {
		key, value := kv[0], kv[1]
		switch key {
		case "version", "dedup-cache-models":
			continue
		case "load-on-startup":
			on, err := strconv.ParseBool(value)
			if err != nil {
				return out, fmt.Errorf("load-on-startup: %w", err)
			}
			out.loadOnStartup = &on
			continue
		case "stop-timeout":
			seconds, err := strconv.Atoi(value)
			if err != nil || seconds < 0 {
				return out, fmt.Errorf("stop-timeout must be a nonnegative number of seconds")
			}
			out.stopTimeout = time.Duration(seconds) * time.Second
			continue
		}
		if name, ok := envName[key]; ok {
			key = name
		}
		f := fs.Lookup(key)
		if f == nil {
			return out, fmt.Errorf("option '%s' not recognized", kv[0])
		}
		if reservedFlag(key) {
			continue // the router sets these, as llama-server
		}
		if slices.Contains([]string{"model", "model-url", "hf-repo", "docker-repo"}, canonicalFlag(key)) {
			out.model = true
		}
		if isBoolFlag(f) {
			on, err := parsePresetBool(value)
			if err != nil {
				return out, fmt.Errorf("%s: %w", kv[0], err)
			}
			value = strconv.FormatBool(on)
		}
		out.args = append(out.args, "--"+key+"="+value)
	}
	return out, nil
}

func parsePresetBool(value string) (bool, error) {
	switch strings.ToLower(value) {
	case "1", "true", "on", "yes", "enabled":
		return true, nil
	case "0", "false", "off", "no", "disabled":
		return false, nil
	}
	return false, fmt.Errorf("invalid boolean %q", value)
}

// newModelRouter collects the models from the cache, --models-dir and
// --models-preset, as llama-server's load_models: a directory model
// replaces a cached one of the same name, and a preset section configures
// the model it names or defines a new one.
func newModelRouter(cfg settings, log io.Writer) (*modelRouter, error) {
	executable, err := os.Executable()
	if err != nil {
		return nil, err
	}
	r := &modelRouter{
		cfg: cfg.router, executable: executable, log: log, created: time.Now().Unix(),
		childArgs: childArgs(cfg.flags, cfg.args), childEnv: childEnvironment(os.Environ()),
		models: make(map[string]*routedModel),
		available: func() int64 {
			host, err := hwprobe.Probe()
			if err != nil {
				return 0
			}
			return host.HostAvailable
		},
	}
	r.cfg.defaultStopTimeout = 10 * time.Second
	r.cfg.healthPollInterval = 200 * time.Millisecond
	r.cfg.maxRequestBodyBytes = 32 << 20
	cached, err := checkpoint.ListCached(cfg.modelSource.Cache)
	if err != nil {
		return nil, fmt.Errorf("llama.go: list cached models: %w", err)
	}
	for _, c := range cached {
		r.add(&routedModel{name: c.String(), source: []string{"--hf-repo", c.String()}})
	}
	if cfg.router.dir != "" {
		local, err := modelsFromDir(cfg.router.dir)
		if err != nil {
			return nil, err
		}
		for _, m := range local {
			r.add(m)
		}
	}
	if cfg.router.presetFile != "" {
		if err := r.applyPresets(cfg); err != nil {
			return nil, err
		}
	}
	return r, nil
}

func (r *modelRouter) applyPresets(cfg settings) error {
	file, err := os.Open(cfg.router.presetFile)
	if err != nil {
		return fmt.Errorf("llama.go: --models-preset: %w", err)
	}
	sections, err := parseINI(file)
	_ = file.Close()
	if err != nil {
		return fmt.Errorf("llama.go: --models-preset %s: %w", cfg.router.presetFile, err)
	}
	var global presetOptions
	for _, section := range sections {
		if section.name != "*" {
			continue
		}
		if global, err = renderPreset(cfg.flags, section); err != nil {
			return fmt.Errorf("llama.go: --models-preset [*]: %w", err)
		}
	}
	apply := func(m *routedModel, own presetOptions) {
		m.preset = slices.Concat(global.args, own.args)
		if timeout := cmpDuration(own.stopTimeout, global.stopTimeout); timeout != 0 {
			m.stopTimeout = timeout
		}
		if own.loadOnStartup != nil {
			m.loadOnStartup = *own.loadOnStartup
		} else if global.loadOnStartup != nil {
			m.loadOnStartup = *global.loadOnStartup
		}
	}
	for _, m := range r.models {
		apply(m, presetOptions{})
	}
	for _, section := range sections {
		if section.name == "*" || section.name == "" {
			continue
		}
		own, err := renderPreset(cfg.flags, section)
		if err != nil {
			return fmt.Errorf("llama.go: --models-preset [%s]: %w", section.name, err)
		}
		m := r.models[section.name]
		if m == nil {
			if !own.model {
				return fmt.Errorf("llama.go: --models-preset [%s]: a model that is not cached or in --models-dir needs model or hf-repo", section.name)
			}
			m = &routedModel{name: section.name}
			r.add(m)
		} else if own.model {
			m.source, m.path, m.files = nil, "", nil
		}
		apply(m, own)
	}
	return nil
}

func cmpDuration(values ...time.Duration) time.Duration {
	for _, v := range values {
		if v != 0 {
			return v
		}
	}
	return 0
}

// validate parses every child's arguments, so a broken preset fails at
// startup instead of on the first request.
func (r *modelRouter) validate() error {
	for _, name := range r.names {
		m := r.models[name]
		args := r.argsFor(m, 1)
		if _, err := parseSettings(args, io.Discard, os.LookupEnv); err != nil {
			return fmt.Errorf("llama.go: router model %s: %w", name, err)
		}
	}
	return nil
}

// runRouter serves llama-server's router mode until ctx ends.
func runRouter(ctx context.Context, cfg settings, tlsConfig *tls.Config) error {
	r, err := newModelRouter(cfg, os.Stderr)
	if err != nil {
		return err
	}
	if err := r.validate(); err != nil {
		return err
	}
	var startup []*routedModel
	for _, name := range r.names {
		if m := r.models[name]; m.loadOnStartup {
			startup = append(startup, m)
		}
	}
	if cfg.router.max > 0 && len(startup) > cfg.router.max {
		return fmt.Errorf("llama.go: number of models to load on startup (%d) exceeds --models-max (%d)", len(startup), cfg.router.max)
	}
	if len(r.names) == 0 {
		fmt.Fprintln(os.Stderr, "router: no models found; add GGUF files with --models-dir or --models-preset, or download with --hf-repo")
	}
	for _, name := range r.names {
		fmt.Fprintf(os.Stderr, "router: %s\n", name)
	}
	r.mu.Lock()
	for _, m := range startup {
		r.startLoad(m)
	}
	r.mu.Unlock()
	defer r.shutdown()

	network, address := cfg.listenAddress()
	listener, err := net.Listen(network, address)
	if err != nil {
		return err
	}
	scheme := "http"
	if tlsConfig != nil {
		listener, scheme = tls.NewListener(listener, tlsConfig), "https"
	}
	fmt.Fprintf(os.Stderr, "Routing %d models at %s://%s\n", len(r.names), scheme, listener.Addr())
	srv := &http.Server{
		Handler:           cfg.wrapHandler(r),
		ReadHeaderTimeout: 5 * time.Second,
		BaseContext:       func(net.Listener) context.Context { return ctx },
	}
	done := make(chan error, 1)
	go func() { done <- srv.Serve(listener) }()
	select {
	case err := <-done:
		if errors.Is(err, http.ErrServerClosed) {
			return nil
		}
		return err
	case <-ctx.Done():
		shutdown, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		return srv.Shutdown(shutdown)
	}
}
