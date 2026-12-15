package checkpoint

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"path/filepath"
	"regexp"
	"strings"
)

const (
	dockerAuthURL     = "https://auth.docker.io/token"
	dockerRegistryURL = "https://registry-1.docker.io"
	dockerGGUFLayer   = "application/vnd.docker.ai.gguf.v3"
)

var (
	dockerRepoPattern = regexp.MustCompile(`^[a-z0-9]+(?:[._-][a-z0-9]+)*(?:/[a-z0-9]+(?:[._-][a-z0-9]+)*)*$`)
	dockerTagPattern  = regexp.MustCompile(`^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$`)
	dockerDigest      = regexp.MustCompile(`^sha256:([a-fA-F0-9]{64})$`)
)

// splitDocker parses llama-server's --docker-repo value,
// [<namespace>/]<model>[:tag], with namespace ai/ and tag latest by default.
func splitDocker(value string) (repo, tag string, err error) {
	repo, tag, found := strings.Cut(value, ":")
	if !found {
		tag = "latest"
	}
	if !strings.Contains(repo, "/") {
		repo = "ai/" + repo
	}
	if !dockerRepoPattern.MatchString(repo) || !dockerTagPattern.MatchString(tag) {
		return "", "", fmt.Errorf("--docker-repo must be [namespace/]model[:tag]")
	}
	return repo, tag, nil
}

// dockerLayer is the GGUF layer of a model image manifest.
type dockerLayer struct {
	MediaType string `json:"mediaType"`
	Digest    string `json:"digest"`
	Size      int64  `json:"size"`
}

// docker downloads a Docker Hub model image's GGUF layer as llama-server's
// common_docker_resolve_model does: the first layer whose media type is
// Docker's GGUF type or names GGUF. The layer digest verifies the file, and
// the chosen layer is remembered for --offline.
func (r resolver) docker(ctx context.Context, s Source) (string, error) {
	repo, tag, err := splitDocker(s.Docker)
	if err != nil {
		return "", err
	}
	dir := filepath.Join(r.cache, "docker", filepath.FromSlash(repo))
	dst := filepath.Join(dir, tag+".gguf")
	// The verified identity binds a digest to the file size and modification
	// time. A tag alone cannot identify the contents of a mutable image.
	cached, verified := readVerifiedIdentity(dst)
	if s.Offline {
		if !verified || !cachedCheckpoint(dst, 0) {
			return "", fmt.Errorf("model %s:%s from Docker Hub unavailable in offline cache", repo, tag)
		}
		return dst, nil
	}
	token, err := r.dockerToken(ctx, repo)
	if err != nil {
		return "", err
	}
	layer, err := r.dockerManifest(ctx, repo, tag, token)
	if err != nil {
		return "", err
	}
	sum := strings.ToLower(dockerDigest.FindStringSubmatch(layer.Digest)[1])
	if verified && hex.EncodeToString(cached) == sum && cachedCheckpoint(dst, layer.Size) {
		return dst, nil
	}
	// Stage and verify the replacement before replacing the old tag. A
	// failed or cancelled pull leaves the last verified file usable offline.
	blob := r.dockerRegistry + "/v2/" + repo + "/blobs/sha256:" + sum
	if err := r.downloadFile(ctx, dst, blob, token, layer.Size, sum); err != nil {
		return "", fmt.Errorf("model %s:%s from Docker Hub: %w", repo, tag, err)
	}
	return dst, nil
}

func (r resolver) dockerToken(ctx context.Context, repo string) (string, error) {
	query := url.Values{"service": {"registry.docker.io"}, "scope": {"repository:" + repo + ":pull"}}
	resp, err := r.get(ctx, r.dockerAuth+"?"+query.Encode(), "")
	if err != nil {
		return "", fmt.Errorf("fetch Docker registry token: %w", err)
	}
	defer resp.Body.Close()
	var body struct {
		Token string `json:"token"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&body); err != nil || body.Token == "" {
		return "", fmt.Errorf("the Docker registry token response has no token")
	}
	return body.Token, nil
}

func (r resolver) dockerManifest(ctx context.Context, repo, tag, token string) (dockerLayer, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, r.dockerRegistry+"/v2/"+repo+"/manifests/"+tag, nil)
	if err != nil {
		return dockerLayer{}, fmt.Errorf("invalid Docker manifest request")
	}
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("Accept", "application/vnd.docker.distribution.manifest.v2+json,application/vnd.oci.image.manifest.v1+json")
	resp, err := r.http.Do(req)
	if err != nil {
		return dockerLayer{}, fmt.Errorf("fetch Docker manifest: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return dockerLayer{}, fmt.Errorf("the Docker manifest for %s:%s returned HTTP %d", repo, tag, resp.StatusCode)
	}
	var manifest struct {
		Layers []dockerLayer `json:"layers"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 4<<20)).Decode(&manifest); err != nil {
		return dockerLayer{}, fmt.Errorf("the Docker manifest for %s:%s is not JSON", repo, tag)
	}
	for _, layer := range manifest.Layers {
		if layer.MediaType == dockerGGUFLayer || strings.Contains(layer.MediaType, "gguf") {
			if !dockerDigest.MatchString(layer.Digest) {
				return dockerLayer{}, fmt.Errorf("invalid OCI digest in Docker manifest: %q", layer.Digest)
			}
			if layer.Size <= 0 {
				return dockerLayer{}, fmt.Errorf("the Docker manifest GGUF layer has no size")
			}
			return layer, nil
		}
	}
	return dockerLayer{}, fmt.Errorf("no GGUF layer in Docker manifest for %s:%s", repo, tag)
}
