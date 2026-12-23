// Package atomicfile publishes complete file updates with a same-directory rename.
package atomicfile

import (
	"os"
	"path/filepath"
)

// Write replaces dst atomically after syncing the contents of a private temporary file.
func Write(dst string, write func(*os.File) error) error {
	dir := filepath.Dir(dst)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	file, err := os.CreateTemp(dir, ".write-*")
	if err != nil {
		return err
	}
	defer os.Remove(file.Name())
	if err := write(file); err != nil {
		file.Close()
		return err
	}
	if err := file.Sync(); err != nil {
		file.Close()
		return err
	}
	if err := file.Close(); err != nil {
		return err
	}
	return os.Rename(file.Name(), dst)
}
