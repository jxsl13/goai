package checkpoint

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/jxsl13/goai/internal/atomicfile"
)

var (
	repoComponent = regexp.MustCompile(`^[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}$`)
	quantName     = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9_-]*$`)
)

type hfFile struct {
	Name   string `json:"rfilename"`
	Size   int64  `json:"size"`
	BlobID string `json:"blobId,omitempty"` // Git blob SHA-1 of files stored in Git
	LFS    struct {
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
		// A repository without GGUF files may hold an MLX checkpoint folder.
		if mlx, ok := mlxFiles(index.Files); ok && s.File == "" && quant == "" {
			snapshot, err := r.fetchMLXFolder(ctx, repo, index.Revision, filepath.Join(dir, index.Revision), mlx, s)
			if err == nil && !s.Offline {
				err = atomicfile.Write(indexPath, func(file *os.File) error { return json.NewEncoder(file).Encode(index) })
			}
			return snapshot, err
		}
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

// ResolveSibling uses the model path returned by Resolve to download the GGUF that
// pairs best with its model among the files whose names contain keyword, as
// llama.cpp picks an mmproj for -hf: the deepest directory shared with the
// model, then the exact quantization tag, then the closest quantization
// width. It returns "" when the source names no repository or the
// repository has no such file.
func (s Source) ResolveSibling(ctx context.Context, resolvedModel, keyword string) (string, error) {
	if s.Repo == "" {
		return "", nil
	}
	if err := s.Validate(); err != nil {
		return "", err
	}
	r, done, err := newResolver(s.Cache)
	if err != nil {
		return "", err
	}
	defer done()
	return r.huggingFaceSibling(ctx, s, resolvedModel, keyword)
}

func (r resolver) huggingFaceSibling(ctx context.Context, s Source, resolvedModel, keyword string) (string, error) {
	repo, quant, err := splitRepo(s.Repo)
	if err != nil {
		return "", err
	}
	dir := filepath.Join(r.cache, "hf", filepath.FromSlash(repo))
	// Resolve already saved this index. A second hub lookup could pair the
	// loaded model with a projector from a different revision.
	index, err := r.readHFIndex(ctx, repo, filepath.Join(dir, "index.json"), Source{Offline: true})
	if err != nil {
		return "", err
	}
	model, err := pickModel(index.Files, s.File, quant)
	if err != nil {
		return "", err
	}
	if !modelPath(model) || filepath.Join(dir, index.Revision, filepath.FromSlash(model)) != filepath.Clean(resolvedModel) {
		return "", fmt.Errorf("Hugging Face index no longer matches the resolved model snapshot")
	}
	file, ok := bestSibling(index.Files, model, keyword, quant)
	if !ok {
		return "", nil
	}
	if !modelPath(file.Name) || file.Size < 24 || !validHash(file.LFS.SHA256, 32) {
		return "", fmt.Errorf("Hugging Face file %q is missing its size or SHA-256 metadata", file.Name)
	}
	endpoint := r.hub + "/" + repo + "/resolve/" + index.Revision + "/" + escapePath(file.Name)
	dst := filepath.Join(dir, index.Revision, filepath.FromSlash(file.Name))
	if err := r.fetchFile(ctx, dst, endpoint, s.Token, file.Size, file.LFS.SHA256, s.Offline); err != nil {
		return "", fmt.Errorf("%s: %w", file.Name, err)
	}
	return dst, nil
}

var ggufTag = regexp.MustCompile(`(?i)[-.]([A-Z0-9_]+)$`)

// quantBits is the first number of a GGUF file's quantization tag, as
// llama.cpp reads it: Q4_K_M is 4, F16 and BF16 are 16.
func quantBits(name string) int {
	name = strings.ToLower(name)
	prefix, ok := strings.CutSuffix(name, ".gguf")
	if !ok {
		return 0
	}
	if m := shardPattern.FindStringSubmatch(name); m != nil {
		prefix = m[1]
	}
	m := ggufTag.FindStringSubmatch(prefix)
	if m == nil {
		return 0
	}
	return tagBits(m[1])
}

func tagBits(tag string) int {
	start := strings.IndexAny(tag, "0123456789")
	if start < 0 {
		return 0
	}
	end := start
	for end < len(tag) && tag[end] >= '0' && tag[end] <= '9' {
		end++
	}
	n, _ := strconv.Atoi(tag[start:end])
	return n
}

// bestSibling is llama.cpp's find_best_sibling.
func bestSibling(files []hfFile, model, keyword, tag string) (hfFile, bool) {
	tag = strings.ToUpper(tag)
	keyword = strings.ToLower(keyword)
	modelBits := quantBits(model)
	if tag != "" {
		modelBits = tagBits(tag)
	}
	modelDir := strings.Split(model, "/")
	modelDir = modelDir[:len(modelDir)-1]
	var best hfFile
	var bestDepth, bestDiff int
	var bestExact, found bool
	for _, f := range files {
		if f.Name == model || !modelPath(f.Name) || !strings.Contains(strings.ToLower(path.Base(f.Name)), keyword) {
			continue
		}
		dir := strings.Split(f.Name, "/")
		dir = dir[:len(dir)-1]
		if len(dir) > len(modelDir) || !slices.Equal(dir, modelDir[:len(dir)]) {
			continue
		}
		depth := len(dir)
		diff := quantBits(f.Name) - modelBits
		if diff < 0 {
			diff = -diff
		}
		exact := tag != "" && strings.Contains(strings.ToUpper(f.Name), "-"+tag+".")
		if !found || depth > bestDepth || depth == bestDepth && exact && !bestExact ||
			depth == bestDepth && exact == bestExact && diff < bestDiff {
			best, bestDepth, bestDiff, bestExact, found = f, depth, diff, exact, true
		}
	}
	return best, found
}
