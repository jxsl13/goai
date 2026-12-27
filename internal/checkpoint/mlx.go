package checkpoint

import (
	"context"
	"crypto/sha1"
	"crypto/sha256"
	"fmt"
	"hash"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/jxsl13/goai/internal/atomicfile"
)

// maxMLXSmallFile caps the files that Git stores directly (configuration,
// tokenizer and template files); weights arrive through LFS.
const maxMLXSmallFile = 64 << 20

// mlxFiles selects the files of an MLX checkpoint in a repository without
// GGUF files: config.json, the safetensors weights and the JSON, Jinja and
// text files that describe the tokenizer and chat template. It reports false
// unless the repository holds both config.json and a safetensors file.
func mlxFiles(files []hfFile) ([]hfFile, bool) {
	var picked []hfFile
	var config, weights bool
	for _, f := range files {
		name := f.Name
		// Only top-level files: an MLX folder is flat.
		if strings.Contains(name, "/") || !modelFileName(name) {
			continue
		}
		switch lower := strings.ToLower(name); {
		case lower == "config.json":
			config = true
		case strings.HasSuffix(lower, ".safetensors"):
			weights = true
		case strings.HasSuffix(lower, ".json"), strings.HasSuffix(lower, ".jinja"), strings.HasSuffix(lower, ".txt"):
		default:
			continue
		}
		picked = append(picked, f)
	}
	return picked, config && weights
}

// modelFileName accepts a plain file name that is safe to create in the
// snapshot directory.
func modelFileName(name string) bool {
	return name != "" && filepath.IsLocal(name) && !strings.ContainsAny(name, "\\:/") && name != "." && name != ".."
}

// fetchMLXFolder downloads an MLX checkpoint into the snapshot directory and
// returns it. Each file is verified before it is kept: LFS files by size and
// SHA-256, files stored in Git by size and Git blob id.
func (r resolver) fetchMLXFolder(ctx context.Context, repo, revision, snapshot string, files []hfFile, s Source) (string, error) {
	for _, file := range files {
		lfs := validHash(file.LFS.SHA256, 32)
		if file.Size < 0 || (!lfs && (!validHash(file.BlobID, 20) || file.Size > maxMLXSmallFile)) {
			return "", fmt.Errorf("Hugging Face file %q is missing its size or checksum metadata", file.Name)
		}
	}
	for _, file := range files {
		dst := filepath.Join(snapshot, file.Name)
		if info, err := os.Stat(dst); err == nil && info.Mode().IsRegular() && info.Size() == file.Size {
			continue
		}
		if s.Offline {
			return "", fmt.Errorf("%s: checkpoint file unavailable in offline cache", file.Name)
		}
		endpoint := r.hub + "/" + repo + "/resolve/" + revision + "/" + escapePath(file.Name)
		if err := r.downloadMLXFile(ctx, dst, endpoint, s.Token, file); err != nil {
			return "", fmt.Errorf("%s: %w", file.Name, err)
		}
	}
	return snapshot, nil
}

func (r resolver) downloadMLXFile(ctx context.Context, dst, endpoint, token string, file hfFile) error {
	resp, err := r.get(ctx, endpoint, token)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.ContentLength >= 0 && resp.ContentLength != file.Size {
		return fmt.Errorf("length %d does not match expected %d bytes", resp.ContentLength, file.Size)
	}
	var digest hash.Hash
	want := strings.ToLower(file.LFS.SHA256)
	if want != "" {
		digest = sha256.New()
	} else {
		// A Git blob id hashes a "blob <size>\0" header before the content.
		digest = sha1.New()
		io.WriteString(digest, "blob "+strconv.FormatInt(file.Size, 10)+"\x00")
		want = strings.ToLower(file.BlobID)
	}
	return atomicfile.Write(dst, func(out *os.File) error {
		n, err := io.Copy(io.MultiWriter(out, digest), io.LimitReader(resp.Body, file.Size+1))
		if err != nil {
			return err
		}
		if n != file.Size {
			return fmt.Errorf("downloaded %d bytes, want %d", n, file.Size)
		}
		if fmt.Sprintf("%x", digest.Sum(nil)) != want {
			return fmt.Errorf("checksum mismatch")
		}
		return nil
	})
}
