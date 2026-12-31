//go:build blas && cgo && (darwin || linux)

package nn_test

import (
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/blas"
)

func BenchmarkBLASProjectedLoss(b *testing.B) {
	be, ok := backend.Get(backend.BLAS)
	if !ok {
		b.Fatal("missing BLAS backend")
	}
	benchProjectedLoss(b, be)
}
