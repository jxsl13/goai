package checkpoint

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"time"

	"github.com/jxsl13/goai/internal/atomicfile"
)

type verifiedIdentity struct {
	SHA256   string
	Size     int64
	Modified time.Time
}

func recordVerifiedIdentity(path, checksum string) error {
	file, err := os.Stat(path)
	if err != nil {
		return err
	}
	id := verifiedIdentity{checksum, file.Size(), file.ModTime()}
	return atomicfile.Write(path+".verified.json", func(dst *os.File) error {
		return json.NewEncoder(dst).Encode(id)
	})
}

// VerifiedFingerprint combines the download-verified SHA-256 of every shard
// when the metadata still belongs to the current file.
func VerifiedFingerprint(path string) (string, bool) {
	names, err := shardFiles(filepath.Base(path))
	if err != nil {
		return "", false
	}
	if len(names) == 1 {
		checksum, ok := readVerifiedIdentity(path)
		return hex.EncodeToString(checksum), ok
	}
	digest := sha256.New()
	for _, name := range names {
		checksum, ok := readVerifiedIdentity(filepath.Join(filepath.Dir(path), name))
		if !ok {
			return "", false
		}
		digest.Write(checksum)
	}
	return hex.EncodeToString(digest.Sum(nil)), true
}

func readVerifiedIdentity(path string) ([]byte, bool) {
	sidecar, err := os.Open(path + ".verified.json")
	if err != nil {
		return nil, false
	}
	defer sidecar.Close()
	var id verifiedIdentity
	if err := json.NewDecoder(io.LimitReader(sidecar, 1024)).Decode(&id); err != nil {
		return nil, false
	}
	file, err := os.Stat(path)
	if err != nil || !file.Mode().IsRegular() || file.Size() != id.Size || !file.ModTime().Equal(id.Modified) {
		return nil, false
	}
	checksum, err := hex.DecodeString(id.SHA256)
	return checksum, err == nil && len(checksum) == sha256.Size
}
