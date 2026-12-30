//go:build blas && cgo && (darwin || linux)

package autograd_test

import (
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/blas"
)

func BenchmarkBLASCheckpointAdapter(b *testing.B) {
	be, ok := backend.Get(backend.BLAS)
	if !ok {
		b.Fatal("missing BLAS backend")
	}
	benchCheckpointAdapter(b, be)
}
