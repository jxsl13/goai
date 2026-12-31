//go:build blas && cgo && (darwin || linux)

package autograd_test

import (
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/blas"
)

func BenchmarkBLASSharedEmbedding(b *testing.B) {
	be, ok := backend.Get(backend.BLAS)
	if !ok {
		b.Fatal("missing BLAS backend")
	}
	benchSharedEmbedding(b, be)
}

func BenchmarkBLASTiedEmbedding(b *testing.B) {
	be, ok := backend.Get(backend.BLAS)
	if !ok {
		b.Fatal("missing BLAS backend")
	}
	benchTiedEmbedding(b, be, false)
}

func BenchmarkBLASTiedProjection(b *testing.B) {
	be, ok := backend.Get(backend.BLAS)
	if !ok {
		b.Fatal("missing BLAS backend")
	}
	benchTiedEmbedding(b, be, true)
}
