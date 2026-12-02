// Package testutil provides shared helpers for GoAI's tests.
package testutil

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

// VenvPython returns the repository virtual environment's interpreter, skipping
// the optional interop test when it is absent. Python uses the invocation path
// to locate its environment, so clean it without resolving the interpreter symlink.
func VenvPython(t testing.TB, repoRoot string) string {
	t.Helper()
	py, err := filepath.Abs(filepath.Join(repoRoot, ".venv", "bin", "python"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(py); errors.Is(err, os.ErrNotExist) {
		t.Skip("no .venv python for NumPy cross-check")
	} else if err != nil {
		t.Fatal(err)
	}
	return py
}
