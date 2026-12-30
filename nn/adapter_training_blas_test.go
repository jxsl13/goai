//go:build blas && cgo && (darwin || linux)

package nn_test

import (
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/blas"
)

func BenchmarkBLASAdapterTraining(b *testing.B) {
	be, ok := backend.Get(backend.BLAS)
	if !ok {
		b.Fatal("BLAS backend unavailable")
	}
	benchAdapterTraining(b, be)
}

func BenchmarkBLASFrozenPrefix(b *testing.B) {
	be, ok := backend.Get(backend.BLAS)
	if !ok {
		b.Fatal("BLAS backend unavailable")
	}
	benchFrozenPrefix(b, be)
}
