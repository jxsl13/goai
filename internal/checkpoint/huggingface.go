package checkpoint

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/url"
	"path"

	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"github.com/jxsl13/goai/internal/atomicfile"
)

var (
	repoComponent = regexp.MustCompile(`^[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}$`)
	quantName     = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9_-]*$`)
)

type hfFile struct {
	Name string `json:"rfilename"`
	Size int64  `json:"size"`
	LFS  struct {
		SHA256 string `json:"sha256"`
	} `json:"lfs"`
}

type hfIndex struct {
	Revision string   `json:"sha"`
	Files    []hfFile `json:"siblings"`
}

func splitRepo(spec string) (repo, quant string, err error) {
	repo, quant, hasQuant := strings.Cut(spec, ":")
	owner, name, ok := strings.Cut(repo, "/")
	if !ok || !repoComponent.MatchString(owner) || !repoComponent.MatchString(name) || (hasQuant && !quantName.MatchString(quant)) {
		return "", "", fmt.Errorf("--hf-repo must have the form owner/repository[:quant]")
	}
	return repo, quant, nil
}

func (r resolver) huggingFace(ctx context.Context, s Source) (string, error) {
	repo, quant, err := splitRepo(s.Repo)
	if err != nil {
		return "", err
	}
	dir := filepath.Join(r.cache, "hf", filepath.FromSlash(repo))
	indexPath := filepath.Join(dir, "index.json")
	index, err := r.readHFIndex(ctx, repo, indexPath, s)
	if err != nil {
		return "", err
	}
	name, err := pickModel(index.Files, s.File, quant)
	if err != nil {
		return "", err
	}
	names, err := shardFiles(name)
	if err != nil {
		return "", err
	}
	files := make(map[string]hfFile, len(index.Files))
	for _, file := range index.Files {
		files[file.Name] = file
	}
	for _, name := range names {
		file, ok := files[name]
		if !ok || !modelPath(name) || file.Size < 24 || !validHash(file.LFS.SHA256, 32) {
			return "", fmt.Errorf("Hugging Face file %q is missing its size or SHA-256 metadata", name)
		}
	}
	snapshot := filepath.Join(dir, index.Revision)
	for _, name := range names {
		file := files[name]
		endpoint := r.hub + "/" + repo + "/resolve/" + index.Revision + "/" + escapePath(name)
		dst := filepath.Join(snapshot, filepath.FromSlash(name))
		if err := r.fetchFile(ctx, dst, endpoint, s.Token, file.Size, file.LFS.SHA256, s.Offline); err != nil {
			return "", fmt.Errorf("%s: %w", name, err)
		}
	}
	if !s.Offline {
		if err := atomicfile.Write(indexPath, func(file *os.File) error { return json.NewEncoder(file).Encode(index) }); err != nil {
			return "", err
		}
	}
	return filepath.Join(snapshot, filepath.FromSlash(name)), nil
}

func (r resolver) readHFIndex(ctx context.Context, repo, cachePath string, s Source) (hfIndex, error) {
	var reader io.ReadCloser
	if s.Offline {
		file, err := os.Open(cachePath)
		if err != nil {
			return hfIndex{}, fmt.Errorf("Hugging Face index unavailable in offline cache: %w", err)
		}
		reader = file
	} else {
		resp, err := r.get(ctx, r.hub+"/api/models/"+repo+"?blobs=true", s.Token)
		if err != nil {
			return hfIndex{}, err
		}
		reader = resp.Body
	}
	defer reader.Close()
	var index hfIndex
	if err := json.NewDecoder(io.LimitReader(reader, 16<<20)).Decode(&index); err != nil {
		return hfIndex{}, fmt.Errorf("read Hugging Face model index: %w", err)
	}
	if !validHash(index.Revision, 20) {
		return hfIndex{}, fmt.Errorf("Hugging Face index has no valid commit SHA")
	}
	return index, nil
}

func escapePath(name string) string {
	parts := strings.Split(name, "/")
	for i, part := range parts {
		parts[i] = url.PathEscape(part)
	}
	return strings.Join(parts, "/")
}

func validHash(value string, size int) bool {
	if len(value) != size*2 {
		return false
	}
	_, err := hex.DecodeString(value)
	return err == nil
}

func pickModel(files []hfFile, explicit, quant string) (string, error) {
	if explicit != "" {
		if slices.ContainsFunc(files, func(f hfFile) bool { return f.Name == explicit }) {
			return explicit, nil
		}
		return "", fmt.Errorf("Hugging Face file %q does not exist in the selected repo", explicit)
	}
	var candidates []string
	for _, f := range files {
		name := f.Name
		base := strings.ToLower(path.Base(name))
		if !modelPath(name) || strings.HasPrefix(base, "mmproj") {
			continue
		}
		if m := shardPattern.FindStringSubmatch(name); m != nil && m[2] != "00001" {
			continue
		}
		candidates = append(candidates, name)
	}
	slices.Sort(candidates)
	if quant == "" {
		if name := findQuant(candidates, "Q4_K_M"); name != "" {
			return name, nil
		}
		if len(candidates) > 0 {
			return candidates[0], nil
		}
		return "", fmt.Errorf("Hugging Face repo has no GGUF models")
	}
	if name := findQuant(candidates, quant); name != "" {
		return name, nil
	}
	return "", fmt.Errorf("Hugging Face repo has no GGUF with quantization %q", quant)
}

func findQuant(candidates []string, quant string) string {
	want := strings.ToUpper(quant)
	for _, name := range candidates {
		base := strings.TrimSuffix(strings.ToUpper(path.Base(name)), ".GGUF")
		if m := shardPattern.FindStringSubmatch(name); m != nil {
			base = strings.ToUpper(path.Base(m[1]))
		}
		if base == want || strings.HasSuffix(base, "-"+want) || strings.HasSuffix(base, "."+want) || strings.HasSuffix(base, "_"+want) {
			return name
		}
	}
	return ""
}
