package checkpoint

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
)

// CachedModel is a Hugging Face model in the download cache, named as
// --hf-repo accepts it.
type CachedModel struct {
	Repo, Tag string
}

func (m CachedModel) String() string { return m.Repo + ":" + m.Tag }

var (
	cachedShard = regexp.MustCompile(`(?i)^(.+)-([0-9]{5})-of-([0-9]{5})$`)
	cachedTag   = regexp.MustCompile(`(?i)[-.]([A-Z0-9_]+)$`)
	// sidecars are the auxiliary GGUFs llama-server leaves out of its list.
	sidecars = []string{"mmproj", "mtp-", "dflash-", "eagle3-", "dspark-"}
)

// ListCached lists the Hugging Face models downloaded into cache, or into
// the default cache when it is empty, as llama-server's --cache-list does:
// one entry per repository and quantization tag, from the first shard of
// each GGUF whose name ends in a tag, without projector and draft files.
func ListCached(cache string) ([]CachedModel, error) {
	cache, err := cacheDir(cache)
	if err != nil {
		return nil, err
	}
	root := filepath.Join(cache, "hf")
	owners, err := os.ReadDir(root)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	} else if err != nil {
		return nil, err
	}
	var out []CachedModel
	seen := make(map[CachedModel]bool)
	for _, owner := range owners {
		if !owner.IsDir() {
			continue
		}
		repos, err := os.ReadDir(filepath.Join(root, owner.Name()))
		if err != nil {
			return nil, err
		}
		for _, repo := range repos {
			if !repo.IsDir() {
				continue
			}
			id := owner.Name() + "/" + repo.Name()
			dir := filepath.Join(root, owner.Name(), repo.Name())
			err := filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
				if err != nil || d.IsDir() {
					return err
				}
				rel, err := filepath.Rel(dir, path)
				if err != nil {
					return err
				}
				// Files sit under their revision: drop that first element.
				_, name, ok := strings.Cut(filepath.ToSlash(rel), "/")
				if !ok {
					return nil
				}
				if tag, ok := listedTag(name); ok {
					m := CachedModel{Repo: id, Tag: tag}
					if !seen[m] {
						seen[m] = true
						out = append(out, m)
					}
				}
				return nil
			})
			if err != nil {
				return nil, err
			}
		}
	}
	slices.SortFunc(out, func(a, b CachedModel) int { return strings.Compare(a.String(), b.String()) })
	return out, nil
}

// listedTag returns the upper-case quantization tag of a listed model file.
func listedTag(name string) (string, bool) {
	prefix, ok := strings.CutSuffix(name, ".gguf")
	if !ok {
		return "", false
	}
	if m := cachedShard.FindStringSubmatch(prefix); m != nil {
		if m[2] != "00001" {
			return "", false
		}
		prefix = m[1]
	}
	for _, s := range sidecars {
		if strings.Contains(prefix, s) {
			return "", false
		}
	}
	m := cachedTag.FindStringSubmatch(prefix)
	if m == nil {
		return "", false
	}
	return strings.ToUpper(m[1]), true
}
