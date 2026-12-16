// Package checkpoint resolves local and remote GGUF model sources.
package checkpoint

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/jxsl13/goai/internal/atomicfile"
)

const hubURL = "https://huggingface.co"

// Source identifies one local file, model URL, Hugging Face model
// repository, or Docker Hub model image.
type Source struct {
	Path    string // local GGUF or the first shard of a local GGUF
	URL     string // HTTP(S) URL to a GGUF
	Repo    string // owner/repository with an optional :quant suffix
	File    string // explicit file within Repo
	Docker  string // Docker Hub model as [namespace/]model[:tag]
	Token   string // Hugging Face bearer token
	Cache   string // model cache directory
	Offline bool   // use only local files and cached snapshots
}

// Validate checks the source without opening files or making HTTP requests.
func (s Source) Validate() error {
	var count int
	for _, v := range []string{s.Path, s.URL, s.Repo, s.Docker} {
		if v != "" {
			count++
		}
	}
	if count != 1 {
		return fmt.Errorf("specify one of --model, --model-url, --hf-repo, or --docker-repo")
	}
	if s.File != "" && s.Repo == "" {
		return fmt.Errorf("--hf-file requires --hf-repo")
	}
	if s.File != "" && !modelPath(s.File) {
		return fmt.Errorf("--hf-file must name a relative GGUF file")
	}
	if s.URL != "" {
		if _, err := modelURL(s.URL); err != nil {
			return err
		}
	}
	if s.Repo != "" {
		_, _, err := splitRepo(s.Repo)
		return err
	}
	if s.Docker != "" {
		_, _, err := splitDocker(s.Docker)
		return err
	}
	return nil
}

// Resolve returns a local path to a complete checkpoint, beginning at its
// first shard when it is split across multiple files.
func (s Source) Resolve(ctx context.Context) (string, error) {
	if err := s.Validate(); err != nil {
		return "", err
	}
	if s.Path != "" {
		return s.Path, nil
	}
	r, done, err := newResolver(s.Cache)
	if err != nil {
		return "", err
	}
	defer done()
	if s.Repo != "" {
		return r.huggingFace(ctx, s)
	}
	if s.Docker != "" {
		return r.docker(ctx, s)
	}
	return r.fromURL(ctx, s)
}

// newResolver prepares downloads into cache; done releases its connections.
func newResolver(cache string) (resolver, func(), error) {
	cache, err := cacheDir(cache)
	if err != nil {
		return resolver{}, nil, err
	}
	transport := &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		DialContext:           (&net.Dialer{Timeout: 15 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
		ForceAttemptHTTP2:     true,
		TLSHandshakeTimeout:   10 * time.Second,
		ResponseHeaderTimeout: 30 * time.Second,
		IdleConnTimeout:       30 * time.Second,
	}
	r := resolver{cache: cache, hub: hubURL, dockerAuth: dockerAuthURL, dockerRegistry: dockerRegistryURL,
		http: &http.Client{Transport: transport, CheckRedirect: redirect}}
	return r, transport.CloseIdleConnections, nil
}

// cacheDir returns cache, or the default model cache when it is empty.
func cacheDir(cache string) (string, error) {
	if cache != "" {
		return cache, nil
	}
	base, err := os.UserCacheDir()
	if err != nil {
		return "", fmt.Errorf("locate model cache: %w", err)
	}
	return filepath.Join(base, "llama.go"), nil
}

type resolver struct {
	cache, hub                 string
	dockerAuth, dockerRegistry string
	http                       *http.Client
}

func redirect(req *http.Request, via []*http.Request) error {
	if len(via) >= 10 {
		return fmt.Errorf("too many model download redirects")
	}
	origin := via[0].URL
	if req.URL.Scheme != "https" && (origin.Scheme == "https" || req.URL.Scheme != "http") {
		return fmt.Errorf("insecure model download redirect")
	}
	if req.URL.Host != origin.Host {
		req.Header.Del("Authorization")
	}
	return nil
}

func (r resolver) get(ctx context.Context, endpoint, token string) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, fmt.Errorf("invalid model download request")
	}
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	resp, err := r.http.Do(req)
	if err != nil {
		// Presigned redirects may carry secrets in the outer URL error.
		var requestErr *url.Error
		if errors.As(err, &requestErr) {
			err = requestErr.Err
		}
		return nil, fmt.Errorf("model download request: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		resp.Body.Close()
		return nil, fmt.Errorf("model host returned HTTP %d", resp.StatusCode)
	}
	return resp, nil
}

func modelURL(address string) (*url.URL, error) {
	u, err := url.Parse(address)
	if err != nil || u.Host == "" || u.User != nil || (u.Scheme != "http" && u.Scheme != "https") || !modelPath(path.Base(u.Path)) {
		return nil, fmt.Errorf("--model-url must be an HTTP(S) URL to a GGUF without embedded credentials")
	}
	u.Fragment = ""
	return u, nil
}

func modelPath(name string) bool {
	return fs.ValidPath(name) && filepath.IsLocal(name) && !strings.ContainsAny(name, "\\:") &&
		strings.HasSuffix(strings.ToLower(name), ".gguf")
}

var shardPattern = regexp.MustCompile(`^(.*)-([0-9]{5})-of-([0-9]{5})\.gguf$`)

func shardFiles(name string) ([]string, error) {
	m := shardPattern.FindStringSubmatch(name)
	if m == nil {
		return []string{name}, nil
	}
	index, _ := strconv.Atoi(m[2])
	count, _ := strconv.Atoi(m[3])
	if index != 1 || count < 1 || count > 999 {
		return nil, fmt.Errorf("select the first GGUF shard of a set of up to 999 files")
	}
	names := make([]string, count)
	for i := range names {
		names[i] = fmt.Sprintf("%s-%05d-of-%05d.gguf", m[1], i+1, count)
	}
	return names, nil
}

func (r resolver) fromURL(ctx context.Context, s Source) (string, error) {
	u, err := modelURL(s.URL)
	if err != nil {
		return "", err
	}
	files, err := shardFiles(path.Base(u.Path))
	if err != nil {
		return "", err
	}
	dir := filepath.Join(r.cache, "url", fmt.Sprintf("%x", sha256.Sum256([]byte(u.String()))))
	for _, name := range files {
		item := *u
		if name != files[0] {
			item.Path = path.Join(path.Dir(u.Path), name)
			item.RawPath = ""
		}
		dst := filepath.Join(dir, name)
		if err := r.fetchFile(ctx, dst, item.String(), "", 0, "", s.Offline); err != nil {
			return "", fmt.Errorf("%s: %w", name, err)
		}
	}
	return filepath.Join(dir, files[0]), nil
}

func (r resolver) fetchFile(ctx context.Context, dst, endpoint, token string, size int64, checksum string, offline bool) error {
	if cachedCheckpoint(dst, size) {
		return nil
	}
	if offline {
		return fmt.Errorf("checkpoint file unavailable in offline cache")
	}
	return r.downloadFile(ctx, dst, endpoint, token, size, checksum)
}

func (r resolver) downloadFile(ctx context.Context, dst, endpoint, token string, size int64, checksum string) error {
	resp, err := r.get(ctx, endpoint, token)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if size > 0 && resp.ContentLength >= 0 && resp.ContentLength != size {
		return fmt.Errorf("model length %d does not match expected %d bytes", resp.ContentLength, size)
	}
	err = atomicfile.Write(dst, func(file *os.File) error {
		hash := sha256.New()
		var dst io.Writer = file
		if checksum != "" {
			dst = io.MultiWriter(file, hash)
		}
		// Validate the signature before streaming the body to disk.
		var magic [4]byte
		if _, err := io.ReadFull(resp.Body, magic[:]); err != nil {
			return err
		}
		if string(magic[:]) != "GGUF" {
			return fmt.Errorf("download is not a GGUF file")
		}
		if _, err := dst.Write(magic[:]); err != nil {
			return err
		}
		var src io.Reader = resp.Body
		if size > 0 {
			src = io.LimitReader(src, size-int64(len(magic))+1)
		}
		n, err := io.Copy(dst, src)
		if err != nil {
			return err
		}
		n += int64(len(magic))
		if n < 24 || (size > 0 && n != size) || (resp.ContentLength >= 0 && n != resp.ContentLength) {
			return fmt.Errorf("invalid model download length %d", n)
		}
		if checksum != "" && !strings.EqualFold(fmt.Sprintf("%x", hash.Sum(nil)), checksum) {
			return fmt.Errorf("model SHA-256 checksum mismatch")
		}
		return nil
	})
	if err == nil && checksum != "" {
		// Calibration can sample the file when a verified identity could not be persisted.
		_ = recordVerifiedIdentity(dst, checksum)
	}
	return err
}

func cachedCheckpoint(path string, size int64) bool {
	file, err := os.Open(path)
	if err != nil {
		return false
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil || !info.Mode().IsRegular() || info.Size() < 24 || (size > 0 && info.Size() != size) {
		return false
	}
	var magic [4]byte
	_, err = io.ReadFull(file, magic[:])
	return err == nil && string(magic[:]) == "GGUF"
}
